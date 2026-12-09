//===- RegionExitInterfaces.cpp - Region exit interfaces ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/RegionExitInterfaces.h"
#include "mlir/Support/WalkResult.h"

using namespace mlir;

#include "mlir/IR/RegionExitInterfaces.cpp.inc"

/// Walk block terminators through propagators and receivers. As described in
/// the LangRef, unregistered operations conservatively propagate region exits;
/// mightHaveTrait preserves that behavior while pruning registered boundaries.
static WalkResult
walkNestedBlockTerminators(MutableArrayRef<Region> regions,
                           function_ref<WalkResult(Operation *)> callback,
                           bool immediateOnly = false) {
  // Regions are visited in reverse to keep the order of the collected
  // predecessors stable for tests that print them.
  for (Region &region : llvm::reverse(regions))
    for (Block &block : region) {
      if (block.empty())
        continue;
      Operation *terminator = &block.back();
      if (!immediateOnly)
        for (Operation &op : block) {
          if (op.getNumRegions() == 0)
            continue;
          if (!op.mightHaveTrait<OpTrait::PropagatesRegionExits>() &&
              !isa<RegionExitReceiverOpInterface>(op))
            continue;
          if (walkNestedBlockTerminators(op.getRegions(), callback)
                  .wasInterrupted())
            return WalkResult::interrupt();
        }
      if (callback(terminator).wasInterrupted())
        return WalkResult::interrupt();
    }
  return WalkResult::advance();
}

SmallVector<RegionExitReceiverOpInterface>
mlir::findPropagatedRegionExitTargets(Operation *terminator, Operation *above) {
  auto regionExit = dyn_cast<RegionExitTerminatorOpInterface>(terminator);
  if (!regionExit)
    return {};
  SmallVector<RegionExitReceiverOpInterface> targets;
  SmallVector<Operation *> potentialTargets;
  regionExit.getPotentialTargets(potentialTargets);
  for (Operation *target : potentialTargets) {
    // Skip targets consumed below the query before looking up the receiver
    // interface.
    if (above && !target->isProperAncestor(above))
      continue;
    if (auto receiver = dyn_cast<RegionExitReceiverOpInterface>(target))
      targets.push_back(receiver);
  }
  return targets;
}

void mlir::getRegionExitPredecessors(
    Operation *receiver, SmallVectorImpl<Operation *> &predecessors) {
  walkNestedBlockTerminators(
      receiver->getRegions(), [&](Operation *terminator) {
        if (auto exit = dyn_cast<RegionExitTerminatorOpInterface>(terminator)) {
          SmallVector<Operation *> targets;
          exit.getPotentialTargets(targets);
          if (llvm::is_contained(targets, receiver))
            predecessors.push_back(terminator);
        }
        return WalkResult::advance();
      });
}

NestedRegionExitInfo mlir::getNestedRegionExitInfo(Operation *op) {
  NestedRegionExitInfo info;
  if (auto receiver = dyn_cast<RegionExitReceiverOpInterface>(op))
    receiver.getExitPredecessors(info.predecessors);
  llvm::erase_if(info.predecessors, [&](Operation *predecessor) {
    return !op->isProperAncestor(predecessor);
  });
  info.hasNestedPredecessors = llvm::any_of(
      info.predecessors, [&](Operation *p) { return p->getParentOp() != op; });
  return info;
}

Region *mlir::getAncestorRegionContaining(Operation *op, Operation *ancestor) {
  Region *region = op->getParentRegion();
  while (region && region->getParentOp() != ancestor)
    region = region->getParentOp()->getParentRegion();
  return region;
}

bool mlir::hasRegionExitLeavingRegion(Region *region) {
  if (!mightHaveRegionExits(region))
    return false;
  return walkNestedBlockTerminators(
             MutableArrayRef<Region>(*region),
             [&](Operation *terminator) {
               for (auto target : findPropagatedRegionExitTargets(terminator))
                 if (!region->isAncestor(target->getParentRegion()))
                   return WalkResult::interrupt();
               return WalkResult::advance();
             })
      .wasInterrupted();
}

bool mlir::hasEscapingRegionExit(Operation *op) {
  return hasRegionExitAboveRoot(op, op);
}

bool mlir::hasRegionExitAboveRoot(Operation *op, Operation *root,
                                  bool immediateOnly) {
  if (op->getNumRegions() == 0 ||
      !op->mightHaveTrait<OpTrait::PropagatesRegionExits>())
    return false;
  return walkNestedBlockTerminators(
             op->getRegions(),
             [&](Operation *terminator) {
               if (!findPropagatedRegionExitTargets(terminator, root).empty())
                 return WalkResult::interrupt();
               return WalkResult::advance();
             },
             immediateOnly)
      .wasInterrupted();
}

LogicalResult mlir::impl::verifyRegionTerminator(Operation *op,
                                                 Operation *terminator,
                                                 StringRef implicitTerminator) {
  bool propagates = op->hasTrait<OpTrait::PropagatesRegionExits>();
  if (propagates) {
    if (auto exit = dyn_cast<RegionExitTerminatorOpInterface>(terminator)) {
      SmallVector<Operation *> targets;
      exit.getPotentialTargets(targets);
      if (!targets.empty() && llvm::all_of(targets, [&](Operation *target) {
            return target->isProperAncestor(op) &&
                   isa<RegionExitReceiverOpInterface>(target);
          }))
        return success();
    }
  }
  auto diag = op->emitOpError("expects regions to end with '");
  diag << implicitTerminator << "'";
  if (propagates)
    diag << " or a propagated region-exit terminator";
  diag << ", found '" << terminator->getName() << "'";
  diag.attachNote() << "in custom textual format, the absence of terminator "
                       "implies '"
                    << implicitTerminator << "'";
  return failure();
}
