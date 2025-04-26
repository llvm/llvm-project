//===- RegionExitInterfaces.h - Region exit interfaces ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_IR_REGIONEXITINTERFACES_H
#define MLIR_IR_REGIONEXITINTERFACES_H

#include "mlir/IR/OpDefinition.h"

namespace mlir {
namespace OpTrait {
/// Propagates region exits to an ancestor receiver. Registered propagators
/// must also implement RegionBranchOpInterface; see the LangRef contract.
template <typename ConcreteType>
class PropagatesRegionExits
    : public TraitBase<ConcreteType, PropagatesRegionExits> {
public:
  static LogicalResult verifyTrait(Operation *op) {
    if (op->getNumRegions() == 0)
      return op->emitOpError(
          "operation with PropagatesRegionExits trait must have regions");
    return success();
  }
};
/// Provide acceptsTerminator for receivers accepting the listed terminators.
template <typename... TerminatorOpTypes>
struct AcceptsRegionExitTerminators {
  template <typename ConcreteType>
  class Impl : public TraitBase<ConcreteType, Impl> {
  public:
    static bool acceptsTerminator(Operation *terminator) {
      return llvm::isa_and_nonnull<TerminatorOpTypes...>(terminator);
    }
  };
};
} // namespace OpTrait

/// Direct region-exit predecessors and nesting information for a queried op.
struct NestedRegionExitInfo {
  /// Region-exit terminators that may target the queried op directly. These
  /// transfer control to the queried op rather than only to an intermediate
  /// PropagatesRegionExits op.
  SmallVector<Operation *> predecessors;

  /// True if any direct predecessor targets the queried op from below the
  /// queried op's immediate region.
  bool hasNestedPredecessors = false;
};

/// Append terminators that may target `receiver`, walking its nested regions.
/// This is the default implementation of the receiver's predecessor query.
void getRegionExitPredecessors(Operation *receiver,
                               SmallVectorImpl<Operation *> &predecessors);

/// Collect region exits targeting `op` using the receiver's predecessor query.
/// Ignore predecessors that are not proper descendants of `op`.
NestedRegionExitInfo getNestedRegionExitInfo(Operation *op);

/// Return the region owned by `ancestor` that contains `op`, or null.
Region *getAncestorRegionContaining(Operation *op, Operation *ancestor);

/// Return true if a region-exit terminator under `region` can target an
/// operation outside it, including the operation that owns the region.
/// Such a region cannot be inlined without retargeting its exits.
bool hasRegionExitLeavingRegion(Region *region);

/// A region exit escapes a query when its target lies outside the queried
/// operation. Unlike `hasRegionExitLeavingRegion`, exits targeting
/// `op` itself do not escape: only proper ancestor receivers count.
bool hasEscapingRegionExit(Operation *op);

/// Return true if an exit under `op` targets a proper ancestor of `root`,
/// preserving the query context during recursive analysis. If `immediateOnly`,
/// examine only the terminators of `op`'s immediate blocks; the caller must
/// visit nested operations itself.
bool hasRegionExitAboveRoot(Operation *op, Operation *root,
                            bool immediateOnly = false);
} // namespace mlir

#include "mlir/IR/RegionExitInterfaces.h.inc"

namespace mlir {
/// Return true if the given region may contain region exits, either
/// because its parent op propagates region exits (PropagatesRegionExits) or
/// because it is the body of a RegionExitReceiverOpInterface op. Used to
/// decide whether post-dominance analysis must account for early-exit paths.
inline bool mightHaveRegionExits(Region *region) {
  Operation *parentOp = region->getParentOp();
  if (!parentOp)
    return false;
  return (parentOp->mightHaveTrait<OpTrait::PropagatesRegionExits>() ||
          isa<RegionExitReceiverOpInterface>(parentOp));
}

/// Return the receivers addressed by `terminator`. If `above` is non-null, only
/// receivers that are proper ancestors of `above` are returned, i.e. the exits
/// that propagate through `above`. If `above` is null, every addressed
/// receiver is returned.
SmallVector<RegionExitReceiverOpInterface>
findPropagatedRegionExitTargets(Operation *terminator,
                                Operation *above = nullptr);
} // namespace mlir

#endif // MLIR_IR_REGIONEXITINTERFACES_H
