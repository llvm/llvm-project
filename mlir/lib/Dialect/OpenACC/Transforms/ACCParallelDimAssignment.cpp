//===- ACCParallelDimAssignment.cpp - Distribute parallel loops -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Assign parallel dimensions and launch widths to scf.parallel loops inside
// acc.compute_region operations.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/OpenACC/Analysis/OpenACCSupport.h"
#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCLaunchPlan.h"
#include "mlir/Dialect/OpenACC/OpenACCParMapping.h"
#include "mlir/Dialect/OpenACC/OpenACCParallelNest.h"
#include "mlir/Dialect/OpenACC/OpenACCParallelPlan.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/Dialect/OpenACC/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Debug.h"

#define GEN_PASS_DEF_ACCPARALLELDIMASSIGNMENT
#include "mlir/Dialect/OpenACC/Transforms/Passes.h.inc"

#define DEBUG_TYPE "acc-parallel-dim-assignment"

using namespace mlir;

namespace {
/// Returns the slot in \p threadWidths or \p blockWidths corresponding to
/// \p parDim.
Value *getDimLoc(const acc::GPUParallelDimAttr &parDim,
                 SmallVector<Value> &threadWidths,
                 SmallVector<Value> &blockWidths) {
  if (parDim.isThreadX())
    return &threadWidths[0];
  if (parDim.isThreadY())
    return &threadWidths[1];
  if (parDim.isThreadZ())
    return &threadWidths[2];
  if (parDim.isBlockX())
    return &blockWidths[0];
  if (parDim.isBlockY())
    return &blockWidths[1];
  if (parDim.isBlockZ())
    return &blockWidths[2];
  llvm_unreachable("Invalid parallel dimension attribute");
}

/// Names a thread dimension in the terms of the mapping: the OpenACC clause
/// when the mapping gives the dimension one, otherwise the GPU dimension.
std::string accNameForThreadDim(acc::GPUParallelDimAttr dim,
                                const acc::ACCToGPUMappingPolicy &policy) {
  if (policy.isGang(dim))
    return "num_gangs";
  if (policy.isWorker(dim))
    return "num_workers";
  if (policy.isVector(dim))
    return "vector_length";
  if (dim.isThreadX())
    return "blockDim.x";
  if (dim.isThreadY())
    return "blockDim.y";
  return "blockDim.z";
}

/// Reports each thread width the launch planner replaced in the compute region.
void emitAdjustedThreadWidthRemarks(
    acc::OpenACCSupport &accSupport, acc::ComputeRegionOp computeRegion,
    ArrayRef<std::pair<acc::GPUParallelDimAttr, std::pair<int64_t, Value>>>
        adjustments,
    const acc::ACCToGPUMappingPolicy &policy) {
  if (!computeRegion->getParentOfType<acc::KernelEnvironmentOp>())
    return;
  for (auto [dim, adjustment] : adjustments) {
    auto [chosenWidth, replaced] = adjustment;
    std::string name = accNameForThreadDim(dim, policy);
    std::string replacedStr;
    if (auto constOp = replaced.getDefiningOp<arith::ConstantIndexOp>()) {
      replacedStr = std::to_string(constOp.value());
    } else {
      replacedStr = accSupport.getVariableName(replaced);
      if (replacedStr.empty())
        replacedStr = "*";
    }
    accSupport.emitRemark(computeRegion, "Generating " + name + "(" +
                                             std::to_string(chosenWidth) +
                                             "), adjusted from " + name + "(" +
                                             replacedStr + ")");
  }
}

/// Reports the launch dimensions the planner set to 1 because no loop or
/// routine uses them.
void emitUnusedLaunchDimsRemark(
    acc::OpenACCSupport &accSupport, acc::ComputeRegionOp computeRegion,
    ArrayRef<std::pair<acc::GPUParallelDimAttr, Value>> parDims,
    const acc::ACCToGPUMappingPolicy &policy) {
  if (parDims.empty())
    return;
  accSupport.emitRemark(
      computeRegion,
      [&]() {
        SmallVector<std::string> accNames;
        for (auto [parDim, width] : parDims) {
          std::string accName = policy.isGang(parDim)     ? "num_gangs"
                                : policy.isWorker(parDim) ? "num_workers"
                                                          : "vector_length";
          if (std::optional<int64_t> widthVal = getConstantIntValue(width))
            accName += "(" + std::to_string(*widthVal) + ")";
          if (!llvm::is_contained(accNames, accName))
            accNames.push_back(accName);
        }
        return "Setting unused " + llvm::join(accNames, ", ") +
               (parDims.size() == 1 ? " launch dimension size"
                                    : " launch dimension sizes") +
               " to 1";
      },
      DEBUG_TYPE);
}

void writeParallelPlan(const acc::ParallelPlan &plan) {
  for (const auto &entry : plan.assignments()) {
    entry.first->setDiscardableAttr(
        acc::GPUParallelDimsAttr::name,
        acc::GPUParallelDimsAttr::get(entry.first->getContext(), entry.second));
  }
}

void applyLaunchPlan(RewriterBase &rewriter,
                     acc::ComputeRegionOp computeRegionOp,
                     const acc::LaunchPlanOptions &launchOptions,
                     ArrayRef<acc::GPUParallelDimAttr> withheldDims,
                     acc::OpenACCSupport &accSupport,
                     acc::HostValueHoistFn hoistHostValues,
                     acc::LaunchSeedFn seedWidths) {
  acc::LaunchPlan launch =
      acc::planDefaultLaunch(computeRegionOp, rewriter, launchOptions,
                             withheldDims, hoistHostValues, seedWidths);
  static acc::DefaultACCToGPUMappingPolicy policy;
  emitAdjustedThreadWidthRemarks(accSupport, computeRegionOp,
                                 launch.adjustedThreadWidths, policy);
  Location loc = computeRegionOp.getLoc();

  for (scf::ParallelOp loop : launch.gridCoversTripCountLoops)
    acc::setGridCoversTripCountAttr(loop);

  SmallVector<std::pair<acc::GPUParallelDimAttr, Value>> unusedParDims;
  for (auto [parDim, width] : launch.unusedLaunchDims) {
    if (width && getConstantIntValue(width) != 1)
      unusedParDims.emplace_back(parDim, width);
  }
  emitUnusedLaunchDimsRemark(accSupport, computeRegionOp, unusedParDims,
                             policy);

  auto shouldCreateNewParWidthOp = [&](Value origVal, Value parDimVal) -> bool {
    if (!origVal)
      return true;
    auto origConstOp = origVal.getDefiningOp<arith::ConstantIndexOp>();
    auto parDimConstOp = parDimVal.getDefiningOp<arith::ConstantIndexOp>();
    if (origConstOp && parDimConstOp)
      return origConstOp.value() != parDimConstOp.value();
    return true;
  };

  SmallVector<Value> newLaunchArgs;
  for (Value launchArg : computeRegionOp.getLaunchArgs()) {
    auto parWidthOp = launchArg.getDefiningOp<acc::ParWidthOp>();
    Value parDimVal;
    acc::GPUParallelDimAttr parDim = parWidthOp.getParDim();
    if (parDim.isSeq()) {
      parDimVal = arith::ConstantIndexOp::create(rewriter, loc, 1);
    } else {
      Value *parDimLoc =
          getDimLoc(parDim, launch.threadWidths, launch.blockWidths);
      parDimVal = *parDimLoc;
    }
    Value origVal = parWidthOp.getLaunchArg();
    if (shouldCreateNewParWidthOp(origVal, parDimVal)) {
      newLaunchArgs.push_back(
          acc::ParWidthOp::create(rewriter, loc, parDimVal, parDim));
    } else {
      newLaunchArgs.push_back(launchArg);
    }
  }

  for (acc::GPUParallelDimAttr parDim : launch.extraParDims) {
    Value parDimVal;
    if (parDim.isSeq()) {
      parDimVal = arith::ConstantIndexOp::create(rewriter, loc, 1);
    } else {
      Value *parDimLoc =
          getDimLoc(parDim, launch.threadWidths, launch.blockWidths);
      parDimVal = *parDimLoc;
    }
    newLaunchArgs.push_back(
        acc::ParWidthOp::create(rewriter, loc, parDimVal, parDim));
  }

  // With multiple launch dimensions, drop redundant seq par_width operands.
  if (newLaunchArgs.size() > 1) {
    llvm::erase_if(newLaunchArgs, [](Value launchArg) {
      if (auto accPw = launchArg.getDefiningOp<acc::ParWidthOp>())
        return cast<acc::GPUParallelDimAttr>(accPw.getParDimAttr()).isSeq();
      return false;
    });
  }

  // The launch block arguments are unused, so the region is updated in place:
  // its launch operands and the matching leading block arguments are swapped,
  // and the body is left as is.
  Block &body = computeRegionOp.getRegion().front();
  unsigned numOldLaunchArgs = computeRegionOp.getLaunchArgs().size();
  for (unsigned i = 0; i < numOldLaunchArgs; ++i) {
    assert(body.getArgument(i).use_empty() && "launch arg should not be used");
  }
  rewriter.modifyOpInPlace(computeRegionOp, [&]() {
    body.eraseArguments(0, numOldLaunchArgs);
    for (unsigned i = 0, e = newLaunchArgs.size(); i < e; ++i)
      body.insertArgument(i, rewriter.getIndexType(),
                          newLaunchArgs[i].getLoc());
    computeRegionOp.getLaunchArgsMutable().assign(newLaunchArgs);
  });
}

class ACCParallelDimAssignment
    : public acc::impl::ACCParallelDimAssignmentBase<ACCParallelDimAssignment> {
public:
  using ACCParallelDimAssignmentBase::ACCParallelDimAssignmentBase;

  void runOnOperation() override {
    LLVM_DEBUG(llvm::dbgs() << "Enter ACCParallelDimAssignment\n");

    FunctionOpInterface funcOp = getOperation();
    SmallVector<acc::ComputeRegionOp> worklist;
    funcOp->walk([&](acc::ComputeRegionOp computeRegionOp) {
      worklist.push_back(computeRegionOp);
    });

    auto cachedAnalysis =
        getCachedParentAnalysis<acc::OpenACCSupport>(funcOp->getParentOp());
    acc::OpenACCSupport &accSupport = cachedAnalysis
                                          ? cachedAnalysis->get()
                                          : getAnalysis<acc::OpenACCSupport>();

    acc::LaunchPlanOptions launchOptions;
    launchOptions.serializeUnsizedDims = serializeUnsizedDims;
    launchOptions.overrideRoutineThread = overrideRoutineThread;
    launchOptions.fallbackGridDim = fallbackGridDim;
    launchOptions.preferredMaxBlocksX = preferredMaxBlocksX;

    IRRewriter rewriter(&getContext());
    for (acc::ComputeRegionOp computeRegionOp : worklist) {
      acc::ParallelPlanOptions parallelOptions;
      acc::ParMapping parMapping = computeRegionOp.getParMapping();
      parallelOptions.maxBlockDims =
          parMapping == acc::ParMapping::explicit_ ? 2 : 1;
      parallelOptions.useDimOrderNestingValidation =
          parMapping == acc::ParMapping::explicit_;

      if (failed(acc::assignParallelDims(computeRegionOp, rewriter,
                                         parallelOptions, launchOptions,
                                         accSupport))) {
        signalPassFailure();
        return;
      }
    }

    funcOp.walk([&](scf::ForOp forOp) {
      forOp->removeDiscardableAttr(acc::GPUParallelDimsAttr::name);
    });

    LLVM_DEBUG(llvm::dbgs() << "Exit ACCParallelDimAssignment\n");
  }
};
} // namespace

LogicalResult mlir::acc::assignParallelDims(
    ComputeRegionOp region, RewriterBase &rewriter,
    const ParallelPlanOptions &parallelOptions,
    const LaunchPlanOptions &launchOptions, OpenACCSupport &accSupport,
    ArrayRef<GPUParallelDimAttr> withheldDims, HostValueHoistFn hoistHostValues,
    LaunchSeedFn seedWidths, bool verifyNesting) {
  ParallelNest nest(region.getOperation());
  ParallelPlan plan = planDefaultParallelism(region, nest, parallelOptions);

  bool hasOutermostLoop =
      llvm::any_of(nest.getLoops(), [](const ParallelNest::Loop &loop) {
        return loop.getDepth() == 1;
      });
  if (hasOutermostLoop) {
    if (auto funcOp = region->getParentOfType<FunctionOpInterface>()) {
      funcOp.walk([&](scf::ForOp forOp) {
        forOp->removeDiscardableAttr(GPUParallelDimsAttr::name);
      });
    }
  }

  if (verifyNesting &&
      failed(verifyParallelPlan(nest, plan, parallelOptions))) {
    region.emitError(
        "assigned parallel dimensions conflict with nested structure");
    return failure();
  }

  writeParallelPlan(plan);
  WalkResult unassigned = region.walk([&](scf::ParallelOp parallelOp) {
    if (getParDimsAttr(parallelOp))
      return WalkResult::advance();
    parallelOp.emitError(
        "parallelism assignment failed for this loop; add an explicit `acc "
        "loop` gang, worker, vector, or seq clause to it");
    return WalkResult::interrupt();
  });
  if (unassigned.wasInterrupted())
    return failure();
  applyLaunchPlan(rewriter, region, launchOptions, withheldDims, accSupport,
                  hoistHostValues, seedWidths);
  return success();
}
