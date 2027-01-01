//===- ReachabilityListener.cpp - Incremental CFG reachability ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Transforms/ReachabilityListener.h"

#include "mlir/Config/mlir-config.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;

/// Return whether `op` may define successors of its block.
static bool mayDefineSuccessors(Operation *op) {
  return op->mightHaveTrait<OpTrait::IsTerminator>() ||
         op->getNumSuccessors() != 0;
}

/// Collect the distinct successors of `block` that are in the same region.
/// A successor in another region is invalid IR that cannot make
/// a block of this region reachable.
static SmallPtrSet<Block *, 2> getRegionSuccessors(Block *block) {
  SmallPtrSet<Block *, 2> successors;
  for (Block *successor : block->getSuccessors())
    if (successor->getParent() == block->getParent())
      successors.insert(successor);
  return successors;
}

void ReachabilityListener::RegionState::traverse(Region *region) {
  // Clear rather than reassign, to keep the allocations for the next
  // traversal.
  reachable.clear();
  uncertain.clear();
  changedBlocks.clear();
  removedBlocks.clear();
  entry = &region->front();
  addReachable({entry}, /*isUncertain=*/false);
}

void ReachabilityListener::RegionState::addReachable(SmallVector<Block *> roots,
                                                     bool isUncertain) {
  while (!roots.empty()) {
    auto [it, inserted] = reachable.try_emplace(roots.pop_back_val());
    if (!inserted)
      continue;
    auto successors = getRegionSuccessors(it->first);
    it->second.append(successors.begin(), successors.end());
    if (isUncertain)
      uncertain.insert(it->first);
    roots.append(it->second);
  }
}

void ReachabilityListener::RegionState::markUncertain(Block *block) {
  SmallVector<Block *> worklist{block};
  while (!worklist.empty()) {
    Block *current = worklist.pop_back_val();
    auto it = reachable.find(current);
    if (it == reachable.end() || !uncertain.insert(current).second)
      continue;
    worklist.append(it->second);
  }
}

LogicalResult ReachabilityListener::RegionState::applyChanges() {
  if (changedBlocks.empty() && removedBlocks.empty())
    return success();
  // Blocks are dropped after the loop, so that the snapshot of a lost block
  // remains available to every changed block that lost an edge to it.
  SmallVector<Block *> unreachable;
  for (Block *changed : changedBlocks) {
    // A removed block is no longer part of the region, and a change in an
    // uncached block cannot make any block reachable.
    if (removedBlocks.contains(changed))
      continue;
    auto it = reachable.find(changed);
    if (it == reachable.end())
      continue;
    // Keep even a disconnected block's snapshot up to date: a later rewrite
    // may reconnect it without querying the block itself. Its added successors
    // must remain uncertain until a traversal establishes their reachability.
    if (changed != entry && changed->hasNoPredecessors())
      markUncertain(changed);
    // Keep the snapshot available while marking lost successors uncertain.
    // A lost self-edge can make that traversal visit `changed` itself.
    const auto &old = it->second;
    auto current = getRegionSuccessors(changed);
    for (Block *lost : old) {
      if (current.contains(lost))
        continue;
      // The successors of a reachable block are reachable, so `lost` has a
      // snapshot unless the cache is inconsistent. This is not expected to
      // happen; the failure is a safety net that forces a traversal.
      auto lostIt = reachable.find(lost);
      if (lostIt == reachable.end())
        return failure();
      // `lost` and every block behind it may have become unreachable. When
      // `lost` is gone or has no predecessors left, it is unreachable; if all
      // of its cached successors are still successors of `changed`, nothing
      // else changed. This is the shape left by folding a constant conditional
      // branch and by merging a block into its predecessor. Any other lost
      // edge leaves the blocks behind `lost` uncertain until a query for one
      // of them traverses the region.
      bool isGone = removedBlocks.contains(lost) || lost->hasNoPredecessors();
      if (isGone && llvm::all_of(lostIt->second, [&](Block *successor) {
            return current.contains(successor);
          })) {
        unreachable.push_back(lost);
        continue;
      }
      markUncertain(lost);
    }
    // Added edges can only make more blocks reachable. Blocks reached from an
    // uncertain block are uncertain as well.
    SmallVector<Block *> roots;
    for (Block *successor : current)
      if (!reachable.contains(successor))
        roots.push_back(successor);
    // Nothing was inserted into `reachable` since `it` was looked up.
    it->second.assign(current.begin(), current.end());
    addReachable(std::move(roots), uncertain.contains(changed));
  }
  // Drop every block that left the region, so that no stale key can match a
  // block inserted later at the same address.
  unreachable.append(removedBlocks.begin(), removedBlocks.end());
  for (Block *block : unreachable) {
    reachable.erase(block);
    uncertain.erase(block);
  }
  changedBlocks.clear();
  removedBlocks.clear();
  return success();
}

bool ReachabilityListener::isBlockReachable(Block *block) {
  Region *region = block->getParent();
  // A detached block is treated as reachable, as is the entry block.
  if (!region || block == &region->front())
    return true;
  if (block->hasNoPredecessors())
    return false;
  auto [it, inserted] = regionStates.try_emplace(region);
  RegionState &state = it->second;
  bool isStale = inserted || state.entry != &region->front();
  if (isStale || failed(state.applyChanges()) ||
      state.uncertain.contains(block))
    state.traverse(region);
  bool result = state.reachable.contains(block);
#if MLIR_ENABLE_EXPENSIVE_PATTERN_API_CHECKS
  assert(result == region->front().isReachable(block) &&
         "reachability cache disagrees with a traversal");
#endif // MLIR_ENABLE_EXPENSIVE_PATTERN_API_CHECKS
  return result;
}

bool ReachabilityListener::isReachable(Operation *op) {
  // A nested region can be locally reachable while its owning operation is in
  // an unreachable block, so check every containing block up to the scope.
  while (Block *block = op->getBlock()) {
    if (!isBlockReachable(block))
      return false;
    Region *region = block->getParent();
    if (!region || region == scope)
      break;
    op = region->getParentOp();
  }
  return true;
}

void ReachabilityListener::notifyBlockInserted(Block *block, Region *previous,
                                               Region::iterator previousIt) {
  Region *region = block->getParent();
  // A block moved within its region keeps its reachability, unless it becomes
  // the entry block, which the next query detects. A block that is new to the
  // region is unreachable until a recorded terminator change adds an edge to
  // it, but a stale entry from an earlier removal cannot be trusted.
  if (previous != region) {
    if (previous)
      markRemoved(previous, block);
    auto it = regionStates.find(region);
    if (it != regionStates.end() && (it->second.removedBlocks.contains(block) ||
                                     it->second.reachable.contains(block)))
      regionStates.erase(it);
  }
  RewriterBase::ForwardingListener::notifyBlockInserted(block, previous,
                                                        previousIt);
}

void ReachabilityListener::notifyBlockErased(Block *block) {
  markRemoved(block->getParent(), block);
  RewriterBase::ForwardingListener::notifyBlockErased(block);
}

void ReachabilityListener::notifyOperationInserted(
    Operation *op, OpBuilder::InsertPoint previous) {
  if (mayDefineSuccessors(op)) {
    markChanged(op->getBlock());
    if (previous.isSet())
      markChanged(previous.getBlock());
  }
  RewriterBase::ForwardingListener::notifyOperationInserted(op, previous);
}

void ReachabilityListener::notifyOperationModified(Operation *op) {
  if (mayDefineSuccessors(op))
    markChanged(op->getBlock());
  RewriterBase::ForwardingListener::notifyOperationModified(op);
}

void ReachabilityListener::notifyOperationErased(Operation *op) {
  if (mayDefineSuccessors(op))
    markChanged(op->getBlock());
  // Do not retain keys for regions that are about to be destroyed.
  for (Region &region : op->getRegions())
    regionStates.erase(&region);
  RewriterBase::ForwardingListener::notifyOperationErased(op);
}
