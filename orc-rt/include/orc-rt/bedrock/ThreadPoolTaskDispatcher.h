//===- ThreadPoolTaskDispatcher.h - Run tasks in a thread pool --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// ThreadPoolTaskDispatcher implementation.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_THREADPOOLTASKDISPATCHER_H
#define ORC_RT_BEDROCK_THREADPOOLTASKDISPATCHER_H

#include "orc-rt/bedrock/TaskDispatcher.h"

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include <vector>

namespace orc_rt {

/// A TaskDispatcher backed by a fixed-size pool of worker threads.
///
/// Each dispatched task is enqueued onto an internal work queue and picked up
/// by a worker thread.
///
/// shutdown() stops new dispatches (subsequent tasks are discarded), waits for
/// the workers to drain any pending tasks, and joins them. It must not be
/// called from one of the pool's own threads (workers or compensation threads;
/// asserted). shutdown() must have been called before the dispatcher is
/// destroyed (asserted). Session guarantees this for its dispatcher.
///
/// When callAsyncAndBlockCurrentThread is called from one of the pool's own
/// threads and the result is not yet ready, the dispatcher spawns a
/// compensation thread to take that thread's place until the result is ready. A
/// compensation thread checks for readiness before taking each task, so it does
/// not take new tasks once the result is ready. If the result becomes ready
/// while the compensation thread is waiting for work, the thread lingers until
/// it is next woken (by a dispatch or by shutdown), then exits. Calls from
/// threads outside the pool spawn nothing, since blocking them does not reduce
/// the pool's capacity.
///
/// Each exiting compensation thread joins the previous one to exit, and
/// shutdown() joins the last one, so every compensation thread is joined
/// exactly once. Exited threads are reclaimed as later ones exit: only the most
/// recently exited one can remain unjoined until shutdown(), which returns only
/// once all compensation threads have exited.
class ThreadPoolTaskDispatcher : public TaskDispatcher {
public:
  ThreadPoolTaskDispatcher(size_t NumThreads);
  /// Requires that shutdown() has been called.
  ~ThreadPoolTaskDispatcher() override;

  ThreadPoolTaskDispatcher(const ThreadPoolTaskDispatcher &) = delete;
  ThreadPoolTaskDispatcher &
  operator=(const ThreadPoolTaskDispatcher &) = delete;
  ThreadPoolTaskDispatcher(ThreadPoolTaskDispatcher &&) = delete;
  ThreadPoolTaskDispatcher &operator=(ThreadPoolTaskDispatcher &&) = delete;

  /// Enqueue a task to be run by a worker thread. Discards the task if
  /// shutdown has been called.
  void dispatch(Task T) override;

  /// Stop accepting tasks, wait for pending tasks to complete, and join the
  /// worker threads. Subsequent calls are no-ops.
  void shutdown() override;

private:
  /// Wait for a task and return it. Returns a null task, without taking a
  /// task, if StopWaiting returns true (checked under M, so it must be cheap
  /// and non-blocking), or if shutdown has been called and Pending is empty.
  template <typename StopWaitingFn>
  Task takeNextTask(StopWaitingFn &&StopWaiting) noexcept;

  void ensureProgressUntil(
      move_only_function<bool() const noexcept> Ready) noexcept override;
  void workerLoop() noexcept;
  void compensationLoop(const move_only_function<bool() const noexcept> &Ready,
                        std::thread &Self) noexcept;

  std::vector<std::thread> Workers;

  std::mutex M;
  std::condition_variable CV;
  /// Set by shutdown. Stops new dispatches and tells worker threads to exit
  /// once they've drained Pending.
  bool Stop = false;
  std::vector<Task> Pending;

  /// Number of live compensation threads. Incremented by ensureProgressUntil
  /// before spawning; decremented by each compensation thread as it exits.
  /// shutdown waits (on CV) for this to reach zero.
  size_t NumCompensationThreads = 0;

  /// The most recently exited compensation thread, not yet joined. Each
  /// exiting compensation thread moves its own handle in here (under M) and
  /// joins the thread it displaced; shutdown joins the final occupant. Whoever
  /// takes a thread out of this slot is responsible for joining it.
  std::thread LastExited;
};

} // namespace orc_rt

#endif // ORC_RT_BEDROCK_THREADPOOLTASKDISPATCHER_H
