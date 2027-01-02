//===- QueueingTaskDispatcher.h - Queue tasks for later ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// QueueingTaskDispatcher class template.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_QUEUEINGTASKDISPATCHER_H
#define ORC_RT_BEDROCK_QUEUEINGTASKDISPATCHER_H

#include "orc-rt/bedrock/TaskDispatcher.h"

#include <deque>
#include <mutex>
#include <optional>
#include <utility>

namespace orc_rt {
namespace detail {

template <typename T> class SynchronizedDeque {
public:
  /// Append V to the queue, or discard it if the queue has been closed.
  ///
  /// A discarded V is destroyed after the lock is released (V is a parameter,
  /// so it outlives Lock), so V's destructor may safely re-enter the queue.
  void push_back(T V) {
    std::scoped_lock<std::mutex> Lock(M);
    if (Closed)
      return;
    Q.push_back(std::move(V));
  }

  /// Close the queue: subsequent push_back calls discard their argument.
  /// Values already in the queue can still be popped.
  void close() {
    std::scoped_lock<std::mutex> Lock(M);
    Closed = true;
  }

  std::optional<T> pop_back() {
    std::scoped_lock<std::mutex> Lock(M);
    if (Q.empty())
      return std::nullopt;
    auto V = std::move(Q.back());
    Q.pop_back();
    return V;
  }

  std::optional<T> pop_front() {
    std::scoped_lock<std::mutex> Lock(M);
    if (Q.empty())
      return std::nullopt;
    auto V = std::move(Q.front());
    Q.pop_front();
    return V;
  }

private:
  std::mutex M;
  bool Closed = false;
  std::deque<T> Q;
};

} // namespace detail

/// A TaskDispatcher that pushes dispatched tasks onto a caller-owned work
/// queue, leaving the caller free to drain the queue however and whenever they
/// choose.
///
/// QueueingTaskDispatcher is intended for use on systems where threads are not
/// available, and for unit tests. For most uses of the ORC runtime,
/// alternatives like ThreadPoolTaskDispatcher are preferred.
///
/// WorkQueue may be any container that stores Task values and supports:
///   - `void push_back(T)`, which appends, or discards its argument if the
///     queue has been closed.
///   - `void close()`, after which push_back discards its argument.
///   - `std::optional<T> pop_back()` and `std::optional<T> pop_front()`,
///     which return `std::nullopt` on an empty queue, and continue to return
///     queued values after close().
/// (e.g. detail::SynchronizedDeque). In multi-threaded setups the WorkQueue
/// type itself is responsible for providing whatever synchronization is
/// needed for concurrent push, close, and drain operations; in particular,
/// close() must be atomic with respect to push_back, so that no value is
/// enqueued after close() returns.
///
/// Since the caller, not the dispatcher, runs queued tasks, shutdown() cannot
/// wait for them to complete: it closes the queue, so subsequent dispatches are
/// discarded. Tasks already in the queue at shutdown remain there for the
/// caller to run or destroy.
///
/// While callAsyncAndBlockCurrentThread waits, the calling thread runs queued
/// tasks in FIFO order until the result is ready. If the queue empties first,
/// the calling thread spins, polling the queue. In single-threaded use that
/// is a livelock, since nothing else can make progress; otherwise the calling
/// thread busy-waits until other threads deliver the result or enqueue more
/// tasks.
template <typename WorkQueueT = detail::SynchronizedDeque<Task>>
class QueueingTaskDispatcher : public TaskDispatcher {
public:
  using WorkQueue = WorkQueueT;

  QueueingTaskDispatcher(WorkQueueT &Pending) : Pending(Pending) {}

  /// Enqueue a task to be run later. Discards the task if shutdown has been
  /// called.
  void dispatch(Task T) override { Pending.push_back(std::move(T)); }

  /// Close the work queue, causing subsequent dispatches to be discarded.
  void shutdown() override { Pending.close(); }

  /// Run all currently-queued tasks in last-in-first-out order, returning when
  /// the queue is empty. Tasks enqueued during draining are run too.
  static void runLIFOUntilEmpty(WorkQueueT &Q) {
    while (auto T = Q.pop_back())
      (*T)();
  }

  /// Run all currently-queued tasks in first-in-first-out order, returning
  /// when the queue is empty. Tasks enqueued during draining are run too.
  static void runFIFOUntilEmpty(WorkQueueT &Q) {
    while (auto T = Q.pop_front())
      (*T)();
  }

private:
  void ensureProgressUntil(
      move_only_function<bool() const noexcept> Ready) noexcept override {
    while (!Ready()) {
      if (auto T = Pending.pop_front())
        (*T)();
    }
  }

  WorkQueueT &Pending;
};

template <typename WorkQueueT>
QueueingTaskDispatcher(WorkQueueT &) -> QueueingTaskDispatcher<WorkQueueT>;

} // namespace orc_rt

#endif // ORC_RT_BEDROCK_QUEUEINGTASKDISPATCHER_H
