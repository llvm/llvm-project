//===- ReachabilityListener.h - Incremental CFG reachability ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares ReachabilityListener, a rewriter listener that maintains
// an incremental CFG reachability cache across rewrites.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TRANSFORMS_REACHABILITYLISTENER_H
#define MLIR_TRANSFORMS_REACHABILITYLISTENER_H

#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {

/// Tracks which blocks are reachable from their region's entry block while
/// patterns rewrite the CFG, so that a driver can skip operations in blocks
/// that a rewrite disconnected. Notifications only record what changed;
/// queries, issued between rewrites, bring the cache up to date.
/// `Block::isReachable` is not used because it traverses the region on every
/// call, while a driver may query once per processed operation. All
/// notifications are forwarded to the wrapped listener.
class ReachabilityListener : public RewriterBase::ForwardingListener {
public:
  ReachabilityListener(RewriterBase::Listener *listener, Region *scope)
      : RewriterBase::ForwardingListener(listener), scope(scope) {}

  /// Return whether `op` is reachable: its block is reachable from the entry
  /// block of its region, and so is every containing block up to `scope`.
  /// Must be called between rewrites, when the IR is in a consistent state.
  bool isReachable(Operation *op);

  /// Drop all cached reachability information.
  void clear() { regionStates.clear(); }

  void notifyBlockInserted(Block *block, Region *previous,
                           Region::iterator previousIt) override;
  void notifyBlockErased(Block *block) override;
  void notifyOperationInserted(Operation *op,
                               OpBuilder::InsertPoint previous) override;
  void notifyOperationModified(Operation *op) override;
  void notifyOperationErased(Operation *op) override;

private:
  /// The reachability cache of one region.
  struct RegionState {
    /// The entry block at the time of the traversal. The traversal starts
    /// from the entry block, so a different entry block invalidates the cache.
    Block *entry = nullptr;
    /// The reachable blocks, mapped to their successors within the region as
    /// of the last query. The snapshots let the next query tell lost edges
    /// from added ones.
    DenseMap<Block *, SmallVector<Block *, 2>> reachable;
    /// Blocks of `reachable` whose reachability could not be decided
    /// incrementally. A query for one of them traverses the region. Marking
    /// and traversing both cost O(blocks), so a lost edge into a loop whose
    /// target keeps other predecessors costs O(blocks) per rewrite if one of
    /// the marked blocks is queried before the next change. Bottom-up
    /// processing has usually popped the operations of these blocks already;
    /// top-down processing pops them next.
    llvm::SmallDenseSet<Block *, 4> uncertain;
    /// Blocks whose terminator changed since the last query, in notification
    /// order, so that the cache evolves deterministically.
    llvm::SmallSetVector<Block *, 4> changedBlocks;
    /// Blocks erased from or moved out of the region since the last query.
    /// Their pointers are only compared, never dereferenced.
    llvm::SmallDenseSet<Block *, 4> removedBlocks;

    /// Rebuild the cache from the entry block of `region`.
    void traverse(Region *region);
    /// Add `roots` and every block reachable from them to `reachable`. The
    /// added blocks are uncertain if `isUncertain` is set.
    void addReachable(SmallVector<Block *> roots, bool isUncertain);
    /// Mark `block` and every block behind it in the snapshots uncertain.
    void markUncertain(Block *block);
    /// Apply the pending changes, if any. On failure, the state is
    /// inconsistent and the region must be traversed again.
    LogicalResult applyChanges();
  };

  /// Record that the terminator of `block` changed. Only tracked regions
  /// record changes, so no pointer to a block of an untracked region is kept.
  void markChanged(Block *block) {
    if (!block)
      return;
    auto it = regionStates.find(block->getParent());
    if (it != regionStates.end())
      it->second.changedBlocks.insert(block);
  }
  /// Record that `block` left `region`.
  void markRemoved(Region *region, Block *block) {
    auto it = regionStates.find(region);
    if (it != regionStates.end())
      it->second.removedBlocks.insert(block);
  }
  bool isBlockReachable(Block *block);

  /// The tracked regions. A region without an entry is traversed by the next
  /// query that needs it.
  DenseMap<Region *, RegionState> regionStates;

  Region *const scope;
};

} // namespace mlir

#endif // MLIR_TRANSFORMS_REACHABILITYLISTENER_H
