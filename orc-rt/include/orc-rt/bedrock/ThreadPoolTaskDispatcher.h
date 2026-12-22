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
/// called from one of the dispatcher's own worker threads. shutdown() must have
/// been called before the dispatcher is destroyed (asserted). Session
/// guarantees this for its dispatcher.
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
  void workerLoop();

  std::vector<std::thread> Workers;

  std::mutex M;
  std::condition_variable CV;
  /// Set by shutdown. Stops new dispatches and tells worker threads to exit
  /// once they've drained Pending.
  bool Stop = false;
  std::vector<Task> Pending;
};

} // namespace orc_rt

#endif // ORC_RT_BEDROCK_THREADPOOLTASKDISPATCHER_H
