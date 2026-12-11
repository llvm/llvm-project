//===- OpenACCParallelPlan.h - OpenACC parallel dimension plans -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Options and results for assigning parallel levels to the scf.parallel loops
// of an acc.compute_region. The planner commits each branch of a loop nest to
// a ParallelPlan, so the IR is only changed when the plan is written out.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_OPENACC_OPENACCPARALLELPLAN_H_
#define MLIR_DIALECT_OPENACC_OPENACCPARALLELPLAN_H_

#include "mlir/Dialect/OpenACC/OpenACC.h"
#include "mlir/Dialect/OpenACC/OpenACCParallelNest.h"
#include "mlir/Dialect/OpenACC/OpenACCUtilsCG.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include <functional>

namespace mlir {
namespace acc {
/// Extension points for a client that needs to change decisions of the default
/// level planner, so the policy it implements does not have to be built into
/// the planner. Each hook is optional; an unset hook leaves the default
/// behavior. A branch is one leaf-to-root path through the loop nest: the
/// innermost loop comes first and the outermost loop last.
struct ParallelPlanHooks {
  /// Called once at the start of each branch, before its levels are read.
  /// Returning true discards the levels the loops in the branch came in with,
  /// so every loop is assigned as if none carried a level. The planner does so
  /// on its own when no loop in the branch carries one.
  std::function<bool(ArrayRef<const ParallelNest::Loop *> branch)>
      onBranchStart;

  /// Called in place of the default level assignment for a branch.
  /// \p levels holds the levels of each loop in \p branch, in the same order,
  /// as the planner has them at that point. The hook edits them and returns
  /// true to replace the default assignment of this branch, or returns false
  /// to leave \p levels untouched and let the default assignment run. A loop
  /// left with no level is assigned sequential.
  std::function<bool(ArrayRef<const ParallelNest::Loop *> branch,
                     MutableArrayRef<SmallVector<GPUParallelDimAttr>> levels)>
      replaceBranchAssignment;
};

/// Options for the default parallel level planner.
struct ParallelPlanOptions {
  /// Dimensions the planner may bring in on its own: the first maxThreadDims of
  /// ThreadX, ThreadY, ThreadZ, and the first maxBlockDims of BlockX, BlockY,
  /// BlockZ. A nest is offered no more of either kind than it has loops to
  /// carry them. Dimensions the region's launch or its loops already name are
  /// available whatever these counts are.
  unsigned maxThreadDims = 1;
  unsigned maxBlockDims = 1;

  /// Trip counts below this are assigned by the small-trip-count rule.
  int64_t smallTripCountThreshold = 16;

  /// Dimensions a loop carries that the planner treats as absent, keyed by that
  /// loop. The loop is planned as if it came in without them. The IR is not
  /// changed until the plan is written.
  llvm::DenseMap<Operation *, llvm::SmallVector<GPUParallelDimAttr>>
      ignoredDims;

  /// Dimensions the planner does not assign within the nest under an outermost
  /// loop, keyed by that loop. A dimension a loop already carries stays on it
  /// unless it is ignored; only the dimensions offered for assignment shrink.
  llvm::DenseMap<Operation *, llvm::SmallVector<GPUParallelDimAttr>>
      withheldDims;

  /// Loops that keep the block levels they carry but take a thread level from
  /// assignment, as if they carried none.
  llvm::SmallPtrSet<Operation *, 4> threadLevelOpenLoops;

  /// Read by verifyParallelPlan. Checks that thread and block dimensions are
  /// ordered X, then Y, then Z from the innermost loop outward, instead of the
  /// default check that no two nested loops share a level. A nest whose levels
  /// were flexibly assigned gets the default check.
  bool useDimOrderNestingValidation = false;

  /// Extension points for overriding decisions of the default planner.
  ParallelPlanHooks hooks;
};

/// Parallel levels for the loops in one compute region. The planner commits
/// entries per branch, so a later branch sees an earlier branch's assignment
/// here rather than on the IR.
class ParallelPlan {
public:
  void assign(scf::ParallelOp op, ArrayRef<GPUParallelDimAttr> dims) {
    levels[op.getOperation()] =
        SmallVector<GPUParallelDimAttr, 4>(dims.begin(), dims.end());
  }

  bool hasAssignment(scf::ParallelOp op) const {
    return levels.contains(op.getOperation());
  }

  SmallVector<GPUParallelDimAttr, 4> getDims(scf::ParallelOp op) const {
    auto it = levels.find(op.getOperation());
    if (it == levels.end()) {
      return {};
    }
    return it->second;
  }

  GPUParallelDimsAttr getAttr(scf::ParallelOp op) const {
    return GPUParallelDimsAttr::get(op.getContext(), getDims(op));
  }

  const llvm::MapVector<Operation *, SmallVector<GPUParallelDimAttr, 4>> &
  assignments() const {
    return levels;
  }

  /// Records whether the last branch planned under the outermost loop \p op
  /// discarded the levels its loops came in with.
  void setFlexiblyAssigned(scf::ParallelOp op, bool flexible) {
    if (flexible) {
      flexiblyAssigned.insert(op.getOperation());
    } else {
      flexiblyAssigned.erase(op.getOperation());
    }
  }

  bool isFlexiblyAssigned(scf::ParallelOp op) const {
    return flexiblyAssigned.contains(op.getOperation());
  }

private:
  llvm::MapVector<Operation *, SmallVector<GPUParallelDimAttr, 4>> levels;
  llvm::SmallPtrSet<Operation *, 4> flexiblyAssigned;
};

/// Assigns parallel levels to every loop in \p region, using the mapping the
/// region carries. Does not change the IR.
ParallelPlan planDefaultParallelism(ComputeRegionOp region,
                                    const ParallelNest &nest,
                                    const ParallelPlanOptions &options);

/// Checks that the levels in \p plan nest correctly under each outermost loop
/// of \p nest.
LogicalResult verifyParallelPlan(const ParallelNest &nest,
                                 const ParallelPlan &plan,
                                 const ParallelPlanOptions &options);
} // namespace acc
} // namespace mlir

#endif // MLIR_DIALECT_OPENACC_OPENACCPARALLELPLAN_H_
