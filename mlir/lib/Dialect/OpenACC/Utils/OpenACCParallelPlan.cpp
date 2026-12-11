//===- OpenACCParallelPlan.cpp - OpenACC parallel dimension planning ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/OpenACC/OpenACCParallelPlan.h"

#include "mlir/Dialect/OpenACC/OpenACCParMapping.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <algorithm>
#include <optional>

using namespace mlir;

namespace mlir {
namespace acc {
namespace {
/// Dimensions already committed for this loop, otherwise the attribute still on
/// the IR. A branch reads this so it sees an earlier branch's assignment before
/// that assignment is written out.
SmallVector<GPUParallelDimAttr> effectiveParDims(scf::ParallelOp op,
                                                 const ParallelPlan &plan) {
  if (plan.hasAssignment(op)) {
    return plan.getDims(op);
  }
  if (auto parDims = getParDimsAttr(op)) {
    return SmallVector<GPUParallelDimAttr>(parDims.getArray().begin(),
                                           parDims.getArray().end());
  }
  return {};
}

/// A loop is redundantly executed when no enclosing loop splits it across
/// blocks; every block then runs it whole. Its reduction results are only
/// partial per block, and a kernel has no grid-wide combine point before they
/// are read back. Enclosing parallel loops are read from the plan first: a
/// previous branch has committed there and has not been written to the IR yet.
bool isRedundantlyExecutedReduction(scf::ParallelOp outerMost,
                                    const ParallelPlan &plan) {
  if (outerMost.getResults().empty()) {
    return false;
  }

  bool enclosed = false;
  Operation *op = outerMost->getParentOp();
  for (; op && !isa<ComputeRegionOp>(op); op = op->getParentOp()) {
    if (!isa<scf::ForOp, scf::ParallelOp, scf::WhileOp>(op)) {
      continue;
    }
    enclosed = true;
    SmallVector<GPUParallelDimAttr> dims;
    if (auto parallel = dyn_cast<scf::ParallelOp>(op)) {
      dims = effectiveParDims(parallel, plan);
    } else if (auto parDims = getParDimsAttr(op)) {
      dims.assign(parDims.getArray().begin(), parDims.getArray().end());
    }
    if (dims.empty()) {
      continue;
    }
    if (llvm::any_of(dims, [](GPUParallelDimAttr parDim) {
          return parDim.isAnyBlock();
        })) {
      return false;
    }
  }
  return op && enclosed;
}

using DimResolver = function_ref<GPUParallelDimsAttr(Operation *)>;

GPUParallelDimsAttr resolveParDims(Operation *op, const ParallelPlan &plan) {
  if (auto parallel = dyn_cast<scf::ParallelOp>(op)) {
    if (plan.hasAssignment(parallel)) {
      return plan.getAttr(parallel);
    }
  }
  return getParDimsAttr(op);
}

/// Check that the loop has no parallelism at the same level as either parent or
/// child loops, at upper levels of parent loops, or at lower levels of child
/// loops.
bool isValidNestedParallelism(LoopLikeOpInterface op,
                              GPUParallelDimsAttr parDimsAttr,
                              DimResolver resolve) {
  // A loop with no parallel dimensions has no level that can overlap a parent
  // or a child, so the nesting check passes.
  if (!parDimsAttr) {
    return true;
  }

  // A block-redundant loop executes independently in every block, so it cannot
  // also distribute its iterations across a block dimension.
  if (hasGPUBlockRedundantAttr(op) &&
      llvm::any_of(parDimsAttr.getArray(), [](GPUParallelDimAttr parDim) {
        return parDim.isAnyBlock();
      })) {
    return false;
  }

  auto isConflicted = [&](LoopLikeOpInterface loopOp, bool parent) -> bool {
    auto loopParDimsAttr = resolve(loopOp.getOperation());
    if (!loopParDimsAttr) {
      return false;
    }
    for (const auto &parDim : parDimsAttr.getArray()) {
      for (const auto &loopParDim : loopParDimsAttr.getArray()) {
        if (parDim.isSeq() || loopParDim.isSeq()) {
          continue;
        }
        if (parent) {
          if (parDim.getOrder() >= loopParDim.getOrder()) {
            return true;
          }
        } else {
          if (parDim.getOrder() <= loopParDim.getOrder()) {
            return true;
          }
        }
      }
    }
    return false;
  };
  LoopLikeOpInterface parent = op;
  while ((parent = parent->getParentOfType<LoopLikeOpInterface>())) {
    if (isConflicted(parent, true)) {
      return false;
    }
  }
  WalkResult result = op->walk([&](LoopLikeOpInterface loopOp) -> WalkResult {
    if (op != loopOp && isConflicted(loopOp, false)) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

/// Dimension-order validation for nested parallelism. Thread dims (ThreadX,
/// ThreadY, ThreadZ) and block dims (BlockX, BlockY, BlockZ) are validated
/// separately. Within each category, X must be on the innermost loop, Y on the
/// next-outer, and Z on the outermost.
bool isValidDimOrderNestedParallelism(LoopLikeOpInterface op,
                                      GPUParallelDimsAttr parDimsAttr,
                                      DimResolver resolve) {
  // A loop with no parallel dimensions has no level that can overlap a parent
  // or a child, so the nesting check passes.
  if (!parDimsAttr) {
    return true;
  }

  auto getThreadDim =
      [](GPUParallelDimsAttr attr) -> std::optional<GPUParallelDimAttr> {
    for (const auto &dim : attr.getArray()) {
      if (dim.isThreadX() || dim.isThreadY() || dim.isThreadZ()) {
        return dim;
      }
    }
    return std::nullopt;
  };

  auto getBlockDim =
      [](GPUParallelDimsAttr attr) -> std::optional<GPUParallelDimAttr> {
    for (const auto &dim : attr.getArray()) {
      if (dim.isBlockX() || dim.isBlockY() || dim.isBlockZ()) {
        return dim;
      }
    }
    return std::nullopt;
  };

  auto isConflicted = [&](LoopLikeOpInterface loopOp, bool isParent) -> bool {
    auto loopParDimsAttr = resolve(loopOp.getOperation());
    if (!loopParDimsAttr) {
      return false;
    }

    auto curThread = getThreadDim(parDimsAttr);
    auto loopThread = getThreadDim(loopParDimsAttr);
    auto curBlock = getBlockDim(parDimsAttr);
    auto loopBlock = getBlockDim(loopParDimsAttr);

    // Validate thread dims within their category (X < Y < Z, inner to outer).
    if (curThread && loopThread) {
      if (isParent && curThread->getOrder() >= loopThread->getOrder()) {
        return true; // child's thread dim should be < parent's
      }
      if (!isParent && curThread->getOrder() <= loopThread->getOrder()) {
        return true; // parent's thread dim should be > child's
      }
    }

    // Validate block dims within their category (X < Y < Z, inner to outer).
    if (curBlock && loopBlock) {
      if (isParent && curBlock->getOrder() >= loopBlock->getOrder()) {
        return true;
      }
      if (!isParent && curBlock->getOrder() <= loopBlock->getOrder()) {
        return true;
      }
    }

    return false;
  };

  // Check parent loops.
  LoopLikeOpInterface parent = op;
  while ((parent = parent->getParentOfType<LoopLikeOpInterface>())) {
    if (isConflicted(parent, /*isParent=*/true)) {
      return false;
    }
  }

  // Check child loops.
  WalkResult result = op->walk([&](LoopLikeOpInterface loopOp) -> WalkResult {
    if (op != loopOp && isConflicted(loopOp, /*isParent=*/false)) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

/// Check that a loop enclosing a call to an ACC routine is partitioned only
/// above the routine's level (for example: a vector routine cannot be called in
/// a loop parallelized at threadX level).
bool isValidRoutineCallNesting(scf::ParallelOp op,
                               GPUParallelDimsAttr parDimsAttr) {
  if (!parDimsAttr) {
    return true;
  }
  std::optional<int> lowestOrder;
  for (GPUParallelDimAttr parDim : parDimsAttr.getArray()) {
    if (parDim.isSeq()) {
      continue;
    }
    if (!lowestOrder || parDim.getOrder() < *lowestOrder) {
      lowestOrder = parDim.getOrder();
    }
  }
  if (!lowestOrder) {
    return true;
  }
  static DefaultACCToGPUMappingPolicy policy;
  WalkResult result = op->walk([&](CallOpInterface callOp) {
    GPUParallelDimAttr routineDim = getAccRoutineCallParDim(callOp, policy);
    if (routineDim && *lowestOrder <= routineDim.getOrder()) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

/// The dimensions withheld anywhere in the region, flattened from the per-loop
/// map. Level assignment reads the same set on every loop.
SmallVector<GPUParallelDimAttr>
collectWithheldDims(const ParallelPlanOptions &options) {
  SmallVector<GPUParallelDimAttr> withheldDims;
  for (const auto &entry : options.withheldDims) {
    for (GPUParallelDimAttr dim : entry.second) {
      insertParDim(withheldDims, dim);
    }
  }
  return withheldDims;
}

/// Check whether \p parDim may be pinned to a width of one rather than
/// partitioned. A descriptive mapping pins every dimension the launch carries
/// that no loop uses. Elsewhere only a withheld level is pinned.
bool pinsUnusedLaunchDim(ParMapping parMapping, GPUParallelDimAttr parDim,
                         ArrayRef<GPUParallelDimAttr> withheldDims) {
  return parMapping == ParMapping::descriptive ||
         llvm::is_contained(withheldDims, parDim);
}

//===----------------------------------------------------------------------===//
// Parallel level planner
//===----------------------------------------------------------------------===//
//
// Computes parallel dimensions for the nested scf.parallel loops of one compute
// region. Each root-to-leaf branch is assigned in turn, and its result is
// committed to the ParallelPlan before the next branch is planned.
//
// The maximal assignment gives block levels from the outermost loop inward,
// then thread levels from the innermost loop outward. Loops that came in with a
// level keep it where the nest allows. Trip counts below the small-trip-count
// threshold are not given a thread level when an enclosing loop can carry it.
//
// The IR is not changed here.
//
//===----------------------------------------------------------------------===//

class ParallelLevelPlanner {
public:
  ParallelLevelPlanner(ComputeRegionOp computeRegion,
                       scf::ParallelOp outermostLoop, const ParallelNest &nest,
                       const ParallelPlanOptions &options, ParallelPlan &plan);

private:
  void initialization(ArrayRef<const ParallelNest::Loop *> branch);
  void getAvailableParallelism();
  void removeIllegalLevels();
  void computeForAllLoops();
  void commitBranch();
  void handleSmallTC();
  bool tryReplaceBranchAssignment();

  /// Maximal assignment: assign block (grid) levels from outer to inner, then
  /// thread levels from inner to outer.
  void maximalAssignment();
  bool validAssignment(GPUParallelDimAttr level, int loopIndex);
  bool isBelowCalledRoutine(GPUParallelDimAttr level, size_t loopIndex);
  bool isOnCurrentPath(scf::ParallelOp op);
  bool hasGridLevelDim(int loopIndex);
  bool hasSmallTripCount(size_t loopIndex);
  bool hasOuterThreadLevelCandidate(size_t loopIndex);

  ComputeRegionOp computeRegionOp;
  scf::ParallelOp outerMost;
  const ParallelNest &nest;
  const ParallelPlanOptions &options;
  ParallelPlan &plan;
  const ParallelNest::Loop *loopInfo{nullptr};
  bool flexibleAssignment = false;

  /// Parallel levels list: pairs of (loop, assigned parallel level).
  SmallVector<
      std::pair<const ParallelNest::Loop *, SmallVector<GPUParallelDimAttr>>>
      parallelLevels;

  /// Per entry of parallelLevels, the highest level of an ACC routine called
  /// inside that loop, or null when it calls none.
  SmallVector<GPUParallelDimAttr> calledRoutineDims;

  /// Levels this branch may assign, thread levels first, then block levels.
  SmallVector<GPUParallelDimAttr> availableLevels;

  /// Loops that already had par_dims at initialization. These constrain
  /// assignment but may still be updated.
  SmallVector<int> givenLevelLoops;
  /// Loops whose parallel level is frozen and must not be reassigned (explicit
  /// sequential, or a small-trip-count freeze).
  SmallVector<int> fixedLevelLoops;

  /// Leaf-to-root paths in the loop nest tree (innermost to outermost).
  SmallVector<SmallVector<const ParallelNest::Loop *>> loopBranches;
};

ParallelLevelPlanner::ParallelLevelPlanner(
    ComputeRegionOp computeRegion, scf::ParallelOp outermostLoop,
    const ParallelNest &parNest, const ParallelPlanOptions &planOptions,
    ParallelPlan &parallelPlan)
    : computeRegionOp(computeRegion), outerMost(outermostLoop), nest(parNest),
      options(planOptions), plan(parallelPlan), loopInfo(nullptr) {
  if (!outerMost) {
    return;
  }
  loopInfo = nest.getLoop(outerMost);
  assert(loopInfo && "outermost loop is not in the nest");
  nest.collectBranches(loopInfo, loopBranches);

  for (auto &branch : loopBranches) {
    initialization(branch);
    getAvailableParallelism();
    computeForAllLoops();
    commitBranch();
  }
}

void ParallelLevelPlanner::initialization(
    ArrayRef<const ParallelNest::Loop *> branch) {
  parallelLevels.clear();
  calledRoutineDims.clear();
  givenLevelLoops.clear();
  fixedLevelLoops.clear();
  flexibleAssignment = false;
  static DefaultACCToGPUMappingPolicy policy;
  // Drop dimensions already attached to a loop when they are above the
  // specialized routine's level. That level is recorded on
  // acc.specialized_routine before this planner runs. removeIllegalLevels
  // applies the same restriction to dimensions available for assignment.
  std::optional<GPUParallelDimAttr> routineParDim;
  if (isInsideACCSpecializedRoutine(computeRegionOp)) {
    if (auto funcOp = outerMost->getParentOfType<FunctionOpInterface>()) {
      routineParDim = getSpecializedRoutineDim(funcOp, policy);
    }
  }
  for (const ParallelNest::Loop *loopInfo : branch) {
    scf::ParallelOp op = loopInfo->getOp();
    bool hadDims = plan.hasAssignment(op) || hasParDimsAttr(op);
    if (hadDims) {
      SmallVector<GPUParallelDimAttr> dimVec;
      auto ignored = options.ignoredDims.find(op.getOperation());
      for (auto dim : effectiveParDims(op, plan)) {
        if (routineParDim && dim.getOrder() > routineParDim->getOrder()) {
          continue;
        }
        if (ignored != options.ignoredDims.end() &&
            llvm::is_contained(ignored->second, dim)) {
          continue;
        }
        dimVec.push_back(dim);
      }
      parallelLevels.push_back({loopInfo, dimVec});
      if (!dimVec.empty()) {
        int loopIndex = parallelLevels.size() - 1;
        // Sequential is an explicit freeze: do not add thread/grid levels
        // later. Under explicit mapping a level the loop comes in with is
        // complete, so it is frozen as well.
        if (dimVec[0].isSeq() ||
            computeRegionOp.getParMapping() == ParMapping::explicit_) {
          fixedLevelLoops.push_back(loopIndex);
        } else {
          givenLevelLoops.push_back(loopIndex);
        }
      }
    } else {
      parallelLevels.push_back({loopInfo, SmallVector<GPUParallelDimAttr>()});
    }

    // A routine call limits every loop enclosing it, on every branch through
    // that loop, and no other loop: a sibling of the call is not limited.
    GPUParallelDimAttr calledRoutineDim = nullptr;
    op->walk([&](CallOpInterface callOp) {
      GPUParallelDimAttr routineDim = getAccRoutineCallParDim(callOp, policy);
      if (routineDim) {
        if (!calledRoutineDim ||
            calledRoutineDim.getOrder() < routineDim.getOrder()) {
          calledRoutineDim = routineDim;
        }
      }
    });
    calledRoutineDims.push_back(calledRoutineDim);
  }

  // Use flexible assignment when none of the loops has an explicit level, or
  // when the client asks for it.
  // TODO: this can be improved, one criteria is checking for perfectly nested
  // parallel loops.
  bool forced =
      options.hooks.onBranchStart && options.hooks.onBranchStart(branch);
  if (forced || (givenLevelLoops.empty() && fixedLevelLoops.empty())) {
    flexibleAssignment = true;
  }
}

void ParallelLevelPlanner::removeIllegalLevels() {
  // In case the loop is in an acc routine, find the corresponding routine
  // level and remove all the levels higher than it, because they are illegal
  // (for example: a loop inside a threadX routine cannot be parallelized at
  // block dim).
  if (isInsideACCSpecializedRoutine(computeRegionOp)) {
    auto funcOp = outerMost->getParentOfType<FunctionOpInterface>();
    static DefaultACCToGPUMappingPolicy policy;
    auto routineParDim = getSpecializedRoutineDim(funcOp, policy);
    llvm::erase_if(availableLevels, [&](const GPUParallelDimAttr &level) {
      return level.getOrder() > routineParDim.getOrder();
    });
  }

  // A reduction whose result is read back inside the kernel needs a grid-wide
  // combine point, and a kernel has none. When such a loop runs once per block
  // it must stay inside one block so every block computes the whole value.
  if (isRedundantlyExecutedReduction(outerMost, plan)) {
    auto isBlock = [](const GPUParallelDimAttr &level) {
      return level.isAnyBlock();
    };
    llvm::erase_if(availableLevels, isBlock);
    // A level the loop already carries is kept by the assignment, so drop it
    // here as well rather than leave the reduction split across blocks.
    for (auto &[loopInfo, levels] : parallelLevels) {
      if (loopInfo->getOp() == outerMost) {
        llvm::erase_if(levels, isBlock);
      }
    }
  }

  // If the outermost loop is block-redundant, it runs redundantly across all
  // thread blocks and must not be worksharing at block/grid level. Remove all
  // block-level dimensions, leaving only thread-level parallelism.
  if (hasGPUBlockRedundantAttr(outerMost)) {
    llvm::erase_if(availableLevels, [&](const GPUParallelDimAttr &level) {
      return level.isAnyBlock();
    });
  }

  auto withheld = options.withheldDims.find(outerMost.getOperation());
  if (withheld != options.withheldDims.end()) {
    for (GPUParallelDimAttr dim : withheld->second) {
      removeParDim(availableLevels, dim);
    }
  }
}

void ParallelLevelPlanner::getAvailableParallelism() {
  availableLevels.clear();
  // Available parallelism levels, outermost first: block levels, then thread.
  auto ctx = computeRegionOp.getContext();
  // Go through the launch arguments and add them to availableLevels as well.
  for (auto arg : computeRegionOp.getLaunchArgs()) {
    if (auto parWidthOp = arg.getDefiningOp<ParWidthOp>()) {
      auto parDim = parWidthOp.getParDim();
      if (!parDim.isSeq()) {
        insertParDim(availableLevels, parDim);
      }
    }
  }
  // Offer the dimensions the options allow, saturated at 3 since a GPU launch
  // has no more of either kind, and capped by the loops there are to carry
  // them: a second dimension of a kind would land on the loop the first one
  // already took.
  constexpr unsigned kMaxDimsPerKind = 3;
  unsigned numLoops = parallelLevels.size();
  unsigned numThreadDims =
      std::min({options.maxThreadDims, kMaxDimsPerKind, numLoops});
  unsigned numBlockDims =
      std::min({options.maxBlockDims, kMaxDimsPerKind, numLoops});
  for (unsigned i = 0; i < numThreadDims; ++i) {
    insertParDim(availableLevels, GPUParallelDimAttr::threadDim(ctx, i));
  }
  for (unsigned i = 0; i < numBlockDims; ++i) {
    insertParDim(availableLevels, GPUParallelDimAttr::blockDim(ctx, i));
  }
  // Remove the parallel dims the loops already use. Dimensions used on the
  // current path are unavailable; dimensions used off the path are restored
  // only if no loop on the path uses them.
  SmallVector<GPUParallelDimAttr> usedOffPath;
  SmallVector<GPUParallelDimAttr> usedOnPath;
  computeRegionOp.walk([&](scf::ParallelOp op) {
    SmallVector<GPUParallelDimAttr> parDims = effectiveParDims(op, plan);
    if (!parDims.empty()) {
      for (auto &dim : parDims) {
        if (flexibleAssignment) {
          insertParDim(availableLevels, dim);
        } else {
          // A level used on the current path is not available, even if a loop
          // off the path uses it too. Both are applied after the walk, removals
          // last, so the order the loops are visited in does not matter.
          if (isOnCurrentPath(op)) {
            insertParDim(usedOnPath, dim);
          } else if (!dim.isSeq()) {
            insertParDim(usedOffPath, dim);
          }
        }
      }
    }
  });
  for (GPUParallelDimAttr dim : usedOffPath) {
    insertParDim(availableLevels, dim);
  }
  for (GPUParallelDimAttr dim : usedOnPath) {
    removeParDim(availableLevels, dim);
  }
  removeIllegalLevels();

  std::reverse(availableLevels.begin(), availableLevels.end());
}

void ParallelLevelPlanner::handleSmallTC() {
  if (computeRegionOp.getParMapping() == ParMapping::explicit_) {
    return;
  }
  std::optional<size_t> foundSmallTC;
  for (size_t i = 0; i < parallelLevels.size(); i++) {
    auto loopInfo = parallelLevels[i].first;
    // Only process innermost loops and loops with small tc children.
    if (!loopInfo->isInnermost() && (!foundSmallTC || i != *foundSmallTC + 1)) {
      continue;
    }
    if (!hasSmallTripCount(i)) {
      continue;
    }
    parallelLevels[i].second.clear();

    if (loopInfo->isOutermost()) {
      // It is the only loop, parallelize at block level.
      auto blockXDim =
          GPUParallelDimAttr::blockXDim(computeRegionOp.getContext());
      if (llvm::is_contained(availableLevels, blockXDim) &&
          !isBelowCalledRoutine(blockXDim, i)) {
        insertParDim(parallelLevels[i].second, blockXDim);
      }
    } else {
      // It is the innermost loop or a loop with small tc children, do not
      // parallelize.
      insertParDim(parallelLevels[i].second,
                   GPUParallelDimAttr::seqDim(computeRegionOp.getContext()));
      foundSmallTC = i;
    }
    // Small-TC choice is frozen, even if this loop had a given level.
    if (!llvm::is_contained(fixedLevelLoops, i)) {
      fixedLevelLoops.push_back(i);
    }
    flexibleAssignment = false;
  }
}

void ParallelLevelPlanner::computeForAllLoops() {
  if (flexibleAssignment) {
    handleSmallTC();
  }
  if (!tryReplaceBranchAssignment() && !availableLevels.empty()) {
    maximalAssignment();
  }

  for (size_t i = 0; i < parallelLevels.size(); i++) {
    if (parallelLevels[i].second.empty()) {
      insertParDim(parallelLevels[i].second,
                   GPUParallelDimAttr::seqDim(computeRegionOp.getContext()));
    }
  }
}

// Gives the client's hook the chance to assign the branch itself. Returns true
// when it did, in which case the default assignment is skipped.
bool ParallelLevelPlanner::tryReplaceBranchAssignment() {
  if (!options.hooks.replaceBranchAssignment) {
    return false;
  }
  SmallVector<const ParallelNest::Loop *> loops;
  SmallVector<SmallVector<GPUParallelDimAttr>> levels;
  for (const auto &entry : parallelLevels) {
    loops.push_back(entry.first);
    levels.push_back(entry.second);
  }
  if (!options.hooks.replaceBranchAssignment(loops, levels)) {
    return false;
  }
  for (size_t i = 0; i < parallelLevels.size(); ++i) {
    parallelLevels[i].second = std::move(levels[i]);
  }
  return true;
}

bool ParallelLevelPlanner::isOnCurrentPath(scf::ParallelOp op) {
  const ParallelNest::Loop *info = nest.getLoop(op);
  return llvm::any_of(parallelLevels,
                      [&](const auto &level) { return level.first == info; });
}

bool ParallelLevelPlanner::validAssignment(GPUParallelDimAttr level,
                                           int loopIndex) {
  // A nested loop needs a lower level than this one, an enclosing loop a
  // higher one.
  auto conflicts = [&](ArrayRef<GPUParallelDimAttr> levels, bool nested) {
    return llvm::any_of(levels, [&](GPUParallelDimAttr dim) {
      if (dim.isSeq()) {
        return false;
      }
      return nested ? dim.getOrder() >= level.getOrder()
                    : dim.getOrder() <= level.getOrder();
    });
  };

  // parallelLevels holds one leaf-to-root path: earlier entries are nested in
  // this loop and later ones enclose it.
  for (auto [k, entry] : llvm::enumerate(parallelLevels)) {
    if (static_cast<int>(k) != loopIndex &&
        conflicts(entry.second, static_cast<int>(k) < loopIndex)) {
      return false;
    }
  }

  // Loops on other branches nested in this one keep their levels, either given
  // in the source or assigned while handling their branch.
  Operation *loopOp = parallelLevels[loopIndex].first->getOp();
  WalkResult result = loopOp->walk([&](scf::ParallelOp nestedOp) {
    if (nestedOp.getOperation() == loopOp || isOnCurrentPath(nestedOp)) {
      return WalkResult::advance();
    }
    SmallVector<GPUParallelDimAttr> parDims = effectiveParDims(nestedOp, plan);
    if (!parDims.empty() && conflicts(parDims, /*nested=*/true)) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

// A loop calling an ACC routine cannot be partitioned at or below the routine's
// level (for example: a threadY routine cannot be called in a loop parallelized
// at threadX level).
bool ParallelLevelPlanner::isBelowCalledRoutine(GPUParallelDimAttr level,
                                                size_t loopIndex) {
  GPUParallelDimAttr routineDim = calledRoutineDims[loopIndex];
  return routineDim && level.getOrder() <= routineDim.getOrder();
}

// Check whether the loop is single-dimension and has a constant trip count
// below the small-TC threshold.
bool ParallelLevelPlanner::hasSmallTripCount(size_t loopIndex) {
  auto parallelOp = parallelLevels[loopIndex].first->getOp();
  ValueRange upperBounds = parallelOp.getUpperBound();
  if (upperBounds.size() != 1) {
    return false;
  }
  std::optional<int64_t> constValue = getConstantIntValue(upperBounds[0]);
  return constValue && *constValue < options.smallTripCountThreshold;
}

// Check whether a loop enclosing this one can take a thread level of
// parallelism in its place.
bool ParallelLevelPlanner::hasOuterThreadLevelCandidate(size_t loopIndex) {
  // parallelLevels holds one leaf-to-root path, so every later entry encloses
  // this loop.
  for (size_t i = loopIndex + 1; i < parallelLevels.size(); i++) {
    if (hasSmallTripCount(i) || llvm::is_contained(fixedLevelLoops, i)) {
      continue;
    }
    // A loop that came in with a grid level is not counted as a candidate,
    // although maximalAssignment can give it a thread level as well.
    if (llvm::is_contained(givenLevelLoops, i) && hasGridLevelDim(i)) {
      continue;
    }
    return true;
  }
  return false;
}

bool ParallelLevelPlanner::hasGridLevelDim(int loopIndex) {
  for (const auto &dim : parallelLevels[loopIndex].second) {
    if (dim.isAnyBlock()) {
      return true;
    }
  }
  return false;
}

void ParallelLevelPlanner::maximalAssignment() {
  // Flexible assignment ignores the levels the loops came in with.
  if (flexibleAssignment) {
    for (auto &level : parallelLevels) {
      level.second.clear();
    }
    givenLevelLoops.clear();
    fixedLevelLoops.clear();
  }

  if (availableLevels.empty() || parallelLevels.empty()) {
    return;
  }
  // Phase 1: Assign block (grid) levels from outer to inner loops, respecting
  // existing fixed assignments and validating compatibility.
  auto gridLevelIndex = availableLevels.size() - 1;
  auto numLoops = parallelLevels.size();
  SmallVector<GPUParallelDimAttr> launchParDims =
      computeRegionOp.getLaunchParDims();
  SmallVector<GPUParallelDimAttr> withheldDims = collectWithheldDims(options);
  // The launch binds only where the region owns it and the mapping keeps the
  // stated widths. A descriptive mapping remaps freely, and an explicit one
  // takes the levels on its loops as complete.
  bool launchBinds =
      !isInsideACCSpecializedRoutine(computeRegionOp) &&
      computeRegionOp.getParMapping() == ParMapping::prescriptive;
  for (size_t count = 0; count < numLoops; ++count) {
    size_t loopIndex = numLoops - 1 - count;
    if (llvm::is_contained(fixedLevelLoops, loopIndex)) {
      continue;
    }
    GPUParallelDimAttr gridLevel = availableLevels[gridLevelIndex];
    // A loop that already has a grid level keeps the one it has.
    if (hasGridLevelDim(loopIndex)) {
      continue;
    }
    // A loop with stated thread levels must still take a grid dimension the
    // launch carries that nothing else covers. Leaving it uncovered would make
    // the loop re-run in full in every block.
    bool mustCoverGridLevel =
        launchBinds && gridLevel.isAnyBlock() &&
        llvm::is_contained(launchParDims, gridLevel) &&
        !pinsUnusedLaunchDim(computeRegionOp.getParMapping(), gridLevel,
                             withheldDims);
    if (llvm::is_contained(givenLevelLoops, loopIndex) && !mustCoverGridLevel) {
      continue;
    }

    // Validate that this assignment doesn't conflict with existing assignments.
    if (isBelowCalledRoutine(gridLevel, loopIndex) ||
        (!flexibleAssignment && !validAssignment(gridLevel, loopIndex))) {
      continue;
    }

    // Assign block level if available.
    if (gridLevel.isAnyBlock()) {
      insertParDim(parallelLevels[loopIndex].second, gridLevel);
      if (gridLevelIndex == 0) {
        break;
      }
      --gridLevelIndex;
    } else {
      // Stop if we encounter a non-block (thread) level.
      break;
    }
  }

  // Phase 2: Assign thread levels (threadY/threadX) from inner to outer loops,
  // continuing from where we left off in availableLevels.
  size_t threadLevelIndex = 0;
  size_t loopIndex = 0;

  while (threadLevelIndex <= gridLevelIndex &&
         loopIndex < parallelLevels.size()) {
    // Stop if we've reached a block level.
    if (availableLevels[threadLevelIndex].isAnyBlock()) {
      break;
    }
    // Skip loops whose level is frozen. Given levels may still be updated.
    if (llvm::is_contained(fixedLevelLoops, loopIndex)) {
      ++loopIndex;
      continue;
    }
    // Too few iterations to fill the level. Pass over the loop only when an
    // enclosing one can carry the level instead. Flexible assignment does not
    // pass over small-trip-count loops.
    if (!flexibleAssignment &&
        !llvm::is_contained(givenLevelLoops, loopIndex) &&
        hasSmallTripCount(loopIndex) &&
        hasOuterThreadLevelCandidate(loopIndex)) {
      ++loopIndex;
      continue;
    }
    // A loop that came in with a level keeps it as given when the loop one
    // level up has no level yet and can carry the dim instead. A thread-level-
    // open loop takes a thread level whatever it came in with. A grid level
    // does not stop a loop from also taking a thread level; validAssignment
    // rejects one that conflicts with the nest.
    scf::ParallelOp loopOp = parallelLevels[loopIndex].first->getOp();
    if (llvm::is_contained(givenLevelLoops, loopIndex) &&
        !options.threadLevelOpenLoops.contains(loopOp.getOperation()) &&
        (loopIndex + 1 < numLoops &&
         parallelLevels[loopIndex + 1].second.empty())) {
      ++loopIndex;
      continue;
    }
    // A level at or below a routine called in this loop is illegal here and in
    // every loop enclosing it, so try the next level on the same loop.
    if (isBelowCalledRoutine(availableLevels[threadLevelIndex], loopIndex)) {
      if (threadLevelIndex == gridLevelIndex) {
        break;
      }
      ++threadLevelIndex;
      continue;
    }
    // Validate that this assignment doesn't conflict with existing assignments.
    if (!flexibleAssignment &&
        !validAssignment(availableLevels[threadLevelIndex], loopIndex)) {
      ++loopIndex;
      continue;
    }
    // Assign the current thread level to the current loop.
    insertParDim(parallelLevels[loopIndex].second,
                 availableLevels[threadLevelIndex]);

    // If the next loop does not have a grid (block) dimension, advance to the
    // next loop.
    if (loopIndex + 1 < numLoops) {
      if (!hasGridLevelDim(loopIndex + 1)) {
        loopIndex++;
      }
    }
    // Stop if we've exhausted available levels.
    if (threadLevelIndex == gridLevelIndex) {
      break;
    }
    ++threadLevelIndex;
  }
}

void ParallelLevelPlanner::commitBranch() {
  assert(!parallelLevels.empty() && "parallelLevels is empty");
  for (const auto &level : parallelLevels) {
    assert(!level.second.empty() && "parallel level is null");
    plan.assign(level.first->getOp(), level.second);
  }
  plan.setFlexiblyAssigned(outerMost, flexibleAssignment);
}
} // namespace

ParallelPlan planDefaultParallelism(ComputeRegionOp region,
                                    const ParallelNest &nest,
                                    const ParallelPlanOptions &options) {
  ParallelPlan plan;
  for (const ParallelNest::Loop &loop : nest.getLoops()) {
    if (loop.isOutermost()) {
      ParallelLevelPlanner planner(region, loop.getOp(), nest, options, plan);
    }
  }
  return plan;
}

LogicalResult verifyParallelPlan(const ParallelNest &nest,
                                 const ParallelPlan &plan,
                                 const ParallelPlanOptions &options) {
  auto resolve = [&](Operation *op) { return resolveParDims(op, plan); };
  for (const ParallelNest::Loop &loop : nest.getLoops()) {
    if (!loop.isOutermost()) {
      continue;
    }
    scf::ParallelOp outermost = loop.getOp();
    bool useDimOrder = options.useDimOrderNestingValidation &&
                       !plan.isFlexiblyAssigned(outermost);
    WalkResult result = outermost.walk([&](scf::ParallelOp op) {
      GPUParallelDimsAttr parDims = resolveParDims(op, plan);
      bool valid = useDimOrder
                       ? isValidDimOrderNestedParallelism(op, parDims, resolve)
                       : isValidNestedParallelism(op, parDims, resolve);
      valid = valid && isValidRoutineCallNesting(op, parDims);
      return valid ? WalkResult::advance() : WalkResult::interrupt();
    });
    if (result.wasInterrupted()) {
      return failure();
    }
  }
  return success();
}
} // namespace acc
} // namespace mlir
