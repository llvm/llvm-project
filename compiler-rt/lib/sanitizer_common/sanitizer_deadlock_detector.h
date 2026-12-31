//===-- sanitizer_deadlock_detector.h ---------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is a part of Sanitizer runtime.
// The deadlock detector maintains a directed graph of lock acquisitions.
// When a lock event happens, the detector checks if the locks already held by
// the current thread are reachable from the newly acquired lock.
// Held-lock contexts exclude cycles serialized by a common lock.
//
// The detector can handle only a fixed amount of simultaneously live locks
// (a lock is alive if it has been locked at least once and has not been
// destroyed). When the maximal number of locks is reached the entire graph
// is flushed and the new lock epoch is started. The node ids from the old
// epochs can not be used with any of the detector methods except for
// nodeBelongsToCurrentEpoch().
//
// FIXME: this is work in progress, nothing really works yet.
//
//===----------------------------------------------------------------------===//

#ifndef SANITIZER_DEADLOCK_DETECTOR_H
#define SANITIZER_DEADLOCK_DETECTOR_H

#include "sanitizer_allocator_internal.h"
#include "sanitizer_array_ref.h"
#include "sanitizer_bvgraph.h"
#include "sanitizer_common.h"

namespace __sanitizer {

// Thread-local state for DeadlockDetector.
// It contains the locks currently held by the owning thread.
template <class BV>
class DeadlockDetectorTLS {
 public:
  // No CTOR.
  void clear() {
    bv_.clear();
    write_bv_.clear();
    epoch_ = 0;
    n_recursive_locks = 0;
    n_all_locks_ = 0;
  }

  bool empty() const { return bv_.empty(); }

  void ensureCurrentEpoch(uptr current_epoch) {
    if (epoch_ == current_epoch) return;
    bv_.clear();
    write_bv_.clear();
    epoch_ = current_epoch;
    n_recursive_locks = 0;
    n_all_locks_ = 0;
  }

  uptr getEpoch() const { return epoch_; }

  // Returns true if this is the first (non-recursive) acquisition of this lock.
  bool addLock(uptr lock_id, uptr current_epoch, u32 stk, bool wlock = true) {
    CHECK_EQ(epoch_, current_epoch);
    if (!bv_.setBit(lock_id)) {
      // The lock is already held by this thread, it must be recursive.
      CHECK_LT(n_recursive_locks, ARRAY_SIZE(recursive_locks));
      recursive_locks[n_recursive_locks++] = lock_id;
      return false;
    }
    if (wlock)
      write_bv_.setBit(lock_id);
    CHECK_LT(n_all_locks_, ARRAY_SIZE(all_locks_with_contexts_));
    // lock_id < BV::kSize, can cast to a smaller int.
    u32 lock_id_short = static_cast<u32>(lock_id);
    LockWithContext l = {lock_id_short, stk};
    all_locks_with_contexts_[n_all_locks_++] = l;
    return true;
  }

  void removeLock(uptr lock_id) {
    if (n_recursive_locks) {
      for (sptr i = n_recursive_locks - 1; i >= 0; i--) {
        if (recursive_locks[i] == lock_id) {
          n_recursive_locks--;
          Swap(recursive_locks[i], recursive_locks[n_recursive_locks]);
          return;
        }
      }
    }
    if (!bv_.clearBit(lock_id))
      return;  // probably addLock happened before flush
    write_bv_.clearBit(lock_id);
    if (n_all_locks_) {
      for (sptr i = n_all_locks_ - 1; i >= 0; i--) {
        if (all_locks_with_contexts_[i].lock == static_cast<u32>(lock_id)) {
          Swap(all_locks_with_contexts_[i],
               all_locks_with_contexts_[n_all_locks_ - 1]);
          n_all_locks_--;
          break;
        }
      }
    }
  }

  u32 findLockContext(uptr lock_id) {
    for (uptr i = 0; i < n_all_locks_; i++)
      if (all_locks_with_contexts_[i].lock == static_cast<u32>(lock_id))
        return all_locks_with_contexts_[i].stk;
    return 0;
  }

  const BV &getLocks(uptr current_epoch) const {
    CHECK_EQ(epoch_, current_epoch);
    return bv_;
  }

  uptr getNumLocks() const { return n_all_locks_; }
  uptr getLock(uptr idx) const { return all_locks_with_contexts_[idx].lock; }
  bool isWriteLock(uptr idx) const { return write_bv_.getBit(getLock(idx)); }

 private:
  BV bv_;
  BV write_bv_;
  uptr epoch_;
  uptr recursive_locks[64];
  uptr n_recursive_locks;
  struct LockWithContext {
    u32 lock;
    u32 stk;
  };
  LockWithContext all_locks_with_contexts_[512];
  uptr n_all_locks_;
};

// DeadlockDetector.
// For deadlock detection to work we need one global DeadlockDetector object
// and one DeadlockDetectorTLS object per evey thread.
// This class is not thread safe, all concurrent accesses should be guarded
// by an external lock.
// Most of the methods of this class are not thread-safe (i.e. should
// be protected by an external lock) unless explicitly told otherwise.
template <class BV>
class DeadlockDetector {
 public:
  typedef BV BitVector;

  struct HeldLock {
    u16 id;
    u16 mode;
  };

  struct Edge {
    u16 from;
    u16 to;
    u32 stk_from;
    u32 stk_to;
    int unique_tid;
    HeldLock* held;
    u16 held_count;
    // Next edge with the same source: index + 1, or zero at the end.
    u32 next;
  };

  DeadlockDetector() : n_edges_(0), edge_heads_{} {}
  ~DeadlockDetector() { clearEdges(); }
  DeadlockDetector(const DeadlockDetector&) = delete;
  DeadlockDetector& operator=(const DeadlockDetector&) = delete;

  uptr size() const { return g_.size(); }

  void clear() {
    current_epoch_ = 0;
    available_nodes_.clear();
    recycled_nodes_.clear();
    g_.clear();
    clearEdges();
  }

  // Allocate new deadlock detector node.
  // If we are out of available nodes first try to recycle some.
  // If there is nothing to recycle, flush the graph and increment the epoch.
  // Associate 'data' (opaque user's object) with the new node.
  uptr newNode(uptr data) {
    if (!available_nodes_.empty())
      return getAvailableNode(data);
    if (!recycled_nodes_.empty()) {
      for (sptr i = n_edges_ - 1; i >= 0; i--) {
        if (recycled_nodes_.getBit(edges_[i].from) ||
            recycled_nodes_.getBit(edges_[i].to)) {
          InternalFree(edges_[i].held);
          Swap(edges_[i], edges_[n_edges_ - 1]);
          n_edges_--;
          continue;
        }
        for (uptr held = 0; held < edges_[i].held_count; ++held) {
          if (recycled_nodes_.getBit(edges_[i].held[held].id)) {
            InternalFree(edges_[i].held);
            edges_[i].held = nullptr;
            edges_[i].held_count = 0;
            break;
          }
        }
      }
      // Swap-removal changes edge indices. Rebuild chains in array order.
      internal_memset(edge_heads_, 0, sizeof(edge_heads_));
      for (uptr index = n_edges_; index; --index) {
        Edge& edge = edges_[index - 1];
        edge.next = edge_heads_[edge.from];
        edge_heads_[edge.from] = static_cast<u32>(index);
      }
      CHECK(available_nodes_.empty());
      // removeEdgesFrom was called in removeNode.
      g_.removeEdgesTo(recycled_nodes_);
      available_nodes_.setUnion(recycled_nodes_);
      recycled_nodes_.clear();
      return getAvailableNode(data);
    }
    // We are out of vacant nodes. Flush and increment the current_epoch_.
    current_epoch_ += size();
    recycled_nodes_.clear();
    available_nodes_.setAll();
    g_.clear();
    clearEdges();
    return getAvailableNode(data);
  }

  // Get data associated with the node created by newNode().
  uptr getData(uptr node) const { return data_[nodeToIndex(node)]; }

  bool nodeBelongsToCurrentEpoch(uptr node) {
    return node && (node / size() * size()) == current_epoch_;
  }

  void removeNode(uptr node) {
    uptr idx = nodeToIndex(node);
    CHECK(!available_nodes_.getBit(idx));
    CHECK(recycled_nodes_.setBit(idx));
    g_.removeEdgesFrom(idx);
  }

  void ensureCurrentEpoch(DeadlockDetectorTLS<BV> *dtls) {
    dtls->ensureCurrentEpoch(current_epoch_);
  }

  // Returns true if there is a cycle in the graph after this lock event.
  // Ideally should be called before the lock is acquired so that we can
  // report a deadlock before a real deadlock happens.
  bool onLockBefore(DeadlockDetectorTLS<BV> *dtls, uptr cur_node) {
    ensureCurrentEpoch(dtls);
    uptr cur_idx = nodeToIndex(cur_node);
    return g_.isReachable(cur_idx, dtls->getLocks(current_epoch_));
  }

  u32 findLockContext(DeadlockDetectorTLS<BV> *dtls, uptr node) {
    return dtls->findLockContext(nodeToIndex(node));
  }

  // Add cur_node to the set of locks held currently by dtls.
  void onLockAfter(DeadlockDetectorTLS<BV>* dtls, uptr cur_node, u32 stk = 0,
                   bool wlock = true) {
    ensureCurrentEpoch(dtls);
    uptr cur_idx = nodeToIndex(cur_node);
    dtls->addLock(cur_idx, current_epoch_, stk, wlock);
  }

  // Returns true if all currently held-lock contexts to cur_node exist.
  bool hasAllEdges(DeadlockDetectorTLS<BV> *dtls, uptr cur_node) {
    uptr local_epoch = dtls->getEpoch();
    if (cur_node && local_epoch == current_epoch_ &&
        local_epoch == nodeToEpoch(cur_node)) {
      uptr cur_idx = nodeToIndexUnchecked(cur_node);
      for (uptr i = 0, n = dtls->getNumLocks(); i < n; i++) {
        if (!g_.hasEdge(dtls->getLock(i), cur_idx))
          return false;
      }
      if (n_edges_ == ARRAY_SIZE(edges_))
        return true;
      for (uptr source = 0; source < dtls->getNumLocks(); ++source) {
        u32 index = edge_heads_[dtls->getLock(source)];
        for (; index; index = edges_[index - 1].next) {
          const Edge& edge = edges_[index - 1];
          if (edge.to == cur_idx && hasHeldLocks(edge, dtls))
            break;
        }
        if (!index)
          return false;
      }
      return true;
    }
    return false;
  }

  // Adds observations from currently held locks to cur_node.
  // Should be called before onLockAfter.
  uptr addEdges(DeadlockDetectorTLS<BV> *dtls, uptr cur_node, u32 stk,
                int unique_tid) {
    return addEdges(dtls, cur_node, stk, unique_tid, [] { return 0U; });
  }

  template <class Unwind>
  uptr addEdges(DeadlockDetectorTLS<BV>* dtls, uptr cur_node, u32 stk,
                int unique_tid, Unwind unwind) {
    ensureCurrentEpoch(dtls);
    uptr cur_idx = nodeToIndex(cur_node);
    uptr added_edges[40];
    g_.addEdges(dtls->getLocks(current_epoch_), cur_idx, added_edges,
                ARRAY_SIZE(added_edges));
    uptr n_added_edges = 0;
    for (uptr source = 0; source < dtls->getNumLocks(); ++source) {
      uptr from = dtls->getLock(source);
      u32* link = &edge_heads_[from];
      bool exists = false;
      while (*link) {
        Edge& edge = edges_[*link - 1];
        if (edge.to == cur_idx && hasHeldLocks(edge, dtls)) {
          exists = true;
          break;
        }
        link = &edge.next;
      }
      if (exists)
        continue;
      if (n_edges_ == ARRAY_SIZE(edges_))
        break;
      if (!n_added_edges && !stk)
        stk = unwind();
      uptr held_count = dtls->getNumLocks();
      HeldLock* held =
          static_cast<HeldLock*>(InternalAlloc(held_count * sizeof(*held)));
      for (uptr lock = 0; lock < held_count; ++lock)
        held[lock] = {static_cast<u16>(dtls->getLock(lock)),
                      static_cast<u16>(dtls->isWriteLock(lock))};
      Sort(held, held_count, [](const HeldLock& first, const HeldLock& second) {
        return first.id < second.id;
      });
      Edge edge = {(u16)from,  (u16)cur_idx, dtls->findLockContext(from),  stk,
                   unique_tid, held,         static_cast<u16>(held_count), 0};
      edges_[n_edges_] = edge;
      *link = static_cast<u32>(++n_edges_);
      ++n_added_edges;
    }
    return n_added_edges;
  }

  const Edge* findEdge(uptr from_node, uptr to_node) const {
    uptr from_idx = nodeToIndex(from_node);
    uptr to_idx = nodeToIndex(to_node);
    for (u32 index = edge_heads_[from_idx]; index;
         index = edges_[index - 1].next) {
      if (edges_[index - 1].to == to_idx) {
        return &edges_[index - 1];
      }
    }
    return nullptr;
  }

  // Test-only function. Handles the before/after lock events,
  // returns true if there is a cycle.
  bool onLock(DeadlockDetectorTLS<BV>* dtls, uptr cur_node, u32 stk = 0,
              bool wlock = true) {
    ensureCurrentEpoch(dtls);
    bool is_reachable = !isHeld(dtls, cur_node) && onLockBefore(dtls, cur_node);
    addEdges(dtls, cur_node, stk, 0);
    if (is_reachable) {
      const Edge* cycle[20];
      is_reachable = findGuardedCycle(dtls, cur_node, cycle, ARRAY_SIZE(cycle));
    }
    onLockAfter(dtls, cur_node, stk, wlock);
    return is_reachable;
  }

  // Handles the try_lock event, returns false.
  // When a try_lock event happens (i.e. a try_lock call succeeds) we need
  // to add this lock to the currently held locks, but we should not try to
  // change the lock graph or to detect a cycle.  We may want to investigate
  // whether a more aggressive strategy is possible for try_lock.
  bool onTryLock(DeadlockDetectorTLS<BV>* dtls, uptr cur_node, u32 stk = 0,
                 bool wlock = true) {
    ensureCurrentEpoch(dtls);
    uptr cur_idx = nodeToIndex(cur_node);
    dtls->addLock(cur_idx, current_epoch_, stk, wlock);
    return false;
  }

  // Returns true iff dtls is empty (no locks are currently held) and we can
  // add the node to the currently held locks w/o changing the global state.
  // This operation is thread-safe as it only touches the dtls.
  bool onFirstLock(DeadlockDetectorTLS<BV>* dtls, uptr node, u32 stk = 0,
                   bool wlock = true) {
    if (!dtls->empty()) return false;
    if (dtls->getEpoch() && dtls->getEpoch() == nodeToEpoch(node)) {
      dtls->addLock(nodeToIndexUnchecked(node), nodeToEpoch(node), stk, wlock);
      return true;
    }
    return false;
  }

  // Finds a path between the lock 'cur_node' (currently not held in dtls)
  // and some currently held lock, returns the length of the path
  // or 0 on failure.
  uptr findPathToLock(DeadlockDetectorTLS<BV> *dtls, uptr cur_node, uptr *path,
                      uptr path_size) {
    tmp_bv_.copyFrom(dtls->getLocks(current_epoch_));
    uptr idx = nodeToIndex(cur_node);
    CHECK(!tmp_bv_.getBit(idx));
    uptr res = g_.findShortestPath(idx, tmp_bv_, path, path_size);
    for (uptr i = 0; i < res; i++)
      path[i] = indexToNode(path[i]);
    if (res)
      CHECK_EQ(path[0], cur_node);
    return res;
  }

  uptr findGuardedCycle(DeadlockDetectorTLS<BV>* dtls, uptr cur_node,
                        const Edge** cycle, uptr cycle_size,
                        uptr* path = nullptr) {
    uptr cur_idx = nodeToIndex(cur_node);
    for (uptr max_length = 2; max_length <= cycle_size; ++max_length) {
      for (uptr source = 0; source < dtls->getNumLocks(); ++source) {
        for (u32 index = edge_heads_[dtls->getLock(source)]; index;
             index = edges_[index - 1].next) {
          const Edge& closing = edges_[index - 1];
          if (closing.to != cur_idx || closing.from == cur_idx ||
              !hasHeldLocks(closing, dtls))
            continue;
          if (uptr length =
                  findGuardedPath(cur_idx, closing, cycle, 0, max_length)) {
            if (path)
              for (uptr node = 0; node < length; ++node)
                path[node] = indexToNode(cycle[node]->from);
            return length;
          }
        }
      }
    }
    return 0;
  }

  // Handle the unlock event.
  // This operation is thread-safe as it only touches the dtls.
  void onUnlock(DeadlockDetectorTLS<BV> *dtls, uptr node) {
    if (dtls->getEpoch() == nodeToEpoch(node))
      dtls->removeLock(nodeToIndexUnchecked(node));
  }

  // Tries to handle the lock event w/o writing to global state.
  // Returns true on success.
  // A completed before-lock check allows updating only the dtls.
  bool onLockFast(DeadlockDetectorTLS<BV>* dtls, uptr node, u32 stk = 0,
                  bool wlock = true, bool all_edges = false) {
    if (all_edges || hasAllEdges(dtls, node)) {
      dtls->addLock(nodeToIndexUnchecked(node), nodeToEpoch(node), stk, wlock);
      return true;
    }
    return false;
  }

  bool isHeld(DeadlockDetectorTLS<BV> *dtls, uptr node) const {
    return dtls->getLocks(current_epoch_).getBit(nodeToIndex(node));
  }

  uptr testOnlyGetEpoch() const { return current_epoch_; }
  uptr testOnlyGetNumEdges() const { return n_edges_; }
  bool testOnlyHasEdge(uptr l1, uptr l2) {
    return g_.hasEdge(nodeToIndex(l1), nodeToIndex(l2));
  }
  // idx1 and idx2 are raw indices to g_, not lock IDs.
  bool testOnlyHasEdgeRaw(uptr idx1, uptr idx2) {
    return g_.hasEdge(idx1, idx2);
  }

  void Print() {
    for (uptr from = 0; from < size(); from++)
      for (uptr to = 0; to < size(); to++)
        if (g_.hasEdge(from, to))
          Printf("  %zx => %zx\n", from, to);
  }

 private:
  const HeldLock* findHeldLock(const Edge& edge, uptr id) const {
    ArrayRef<HeldLock> held(edge.held, edge.held_count);
    uptr index = InternalLowerBound(
        held, id,
        [](const HeldLock& lock, uptr value) { return lock.id < value; });
    return index < held.size() && held[index].id == id ? &held[index] : nullptr;
  }

  bool hasHeldLocks(const Edge& edge,
                    const DeadlockDetectorTLS<BV>* dtls) const {
    if (!edge.held_count || edge.held_count != dtls->getNumLocks())
      return false;
    for (uptr index = 0; index < dtls->getNumLocks(); ++index) {
      const HeldLock* held = findHeldLock(edge, dtls->getLock(index));
      if (!held || held->mode != dtls->isWriteLock(index))
        return false;
    }
    return true;
  }

  bool hasCommonWriteLock(const Edge& first, const Edge& second) const {
    for (const HeldLock& held :
         ArrayRef<HeldLock>(first.held, first.held_count)) {
      const HeldLock* other = findHeldLock(second, held.id);
      if (other && (held.mode || other->mode))
        return true;
    }
    return false;
  }

  uptr findGuardedPath(uptr node, const Edge& closing, const Edge** cycle,
                       uptr depth, uptr max_length) {
    if (node == closing.from) {
      cycle[depth] = &closing;
      return depth + 1;
    }
    if (depth + 1 == max_length)
      return 0;
    tmp_bv_.clear();
    tmp_bv_.setBit(closing.from);
    if (!g_.isReachable(node, tmp_bv_))
      return 0;
    for (u32 index = edge_heads_[node]; index; index = edges_[index - 1].next) {
      const Edge& edge = edges_[index - 1];
      if (!edge.held_count || edge.to == node ||
          hasCommonWriteLock(edge, closing))
        continue;
      bool compatible = true;
      for (uptr previous = 0; previous < depth; ++previous) {
        if (edge.to == cycle[previous]->from ||
            hasCommonWriteLock(edge, *cycle[previous])) {
          compatible = false;
          break;
        }
      }
      if (!compatible)
        continue;
      cycle[depth] = &edge;
      if (uptr length =
              findGuardedPath(edge.to, closing, cycle, depth + 1, max_length))
        return length;
    }
    return 0;
  }

  void clearEdges() {
    while (n_edges_) InternalFree(edges_[--n_edges_].held);
    internal_memset(edge_heads_, 0, sizeof(edge_heads_));
  }

  void check_idx(uptr idx) const { CHECK_LT(idx, size()); }

  void check_node(uptr node) const {
    CHECK_GE(node, size());
    CHECK_EQ(current_epoch_, nodeToEpoch(node));
  }

  uptr indexToNode(uptr idx) const {
    check_idx(idx);
    return idx + current_epoch_;
  }

  uptr nodeToIndexUnchecked(uptr node) const { return node % size(); }

  uptr nodeToIndex(uptr node) const {
    check_node(node);
    return nodeToIndexUnchecked(node);
  }

  uptr nodeToEpoch(uptr node) const { return node / size() * size(); }

  uptr getAvailableNode(uptr data) {
    uptr idx = available_nodes_.getAndClearFirstOne();
    data_[idx] = data;
    return indexToNode(idx);
  }

  uptr current_epoch_;
  BV available_nodes_;
  BV recycled_nodes_;
  BV tmp_bv_;
  BVGraph<BV> g_;
  uptr data_[BV::kSize];
  Edge edges_[BV::kSize * 32];
  uptr n_edges_;
  // Source-lock heads use the same one-based encoding as Edge::next.
  // Lookups and DFS visit only that source's edges, not the whole table.
  u32 edge_heads_[BV::kSize];
};

} // namespace __sanitizer

#endif // SANITIZER_DEADLOCK_DETECTOR_H
