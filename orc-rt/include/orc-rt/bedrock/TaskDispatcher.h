//===----------- TaskDispatcher.h - Task dispatch utils ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Task type and TaskDispatcher class.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_TASKDISPATCHER_H
#define ORC_RT_BEDROCK_TASKDISPATCHER_H

#include "orc-rt/support/move_only_function.h"

namespace orc_rt {

/// A unit of work to be run by a TaskDispatcher.
using Task = move_only_function<void()>;

/// Abstract base for classes that dispatch Tasks.
class TaskDispatcher {
public:
  virtual ~TaskDispatcher();

  /// Run the given task.
  virtual void dispatch(Task T) = 0;

  /// Called by Session. Should cause further dispatches to be rejected, and
  /// wait until all previously dispatched tasks have completed.
  ///
  /// Session calls this from its destructor, after the Session has finished
  /// shutting down, so implementations may block (e.g. joining worker
  /// threads). Session never calls it from a task that this dispatcher is
  /// running (so long as the Session itself is not destroyed from such a
  /// task).
  ///
  /// Session always calls shutdown before destroying its dispatcher, so
  /// implementations may require (and assert) that shutdown has been called
  /// before destruction.
  virtual void shutdown() = 0;

private:
  // Defined in orc-rt/bedrock/CallAsyncAndBlockCurrentThread.h.
  template <typename OpFn, typename... ArgTs>
  friend auto callAsyncAndBlockCurrentThread(TaskDispatcher &D, OpFn &&Op,
                                             ArgTs &&...Args) noexcept;

  /// Ensure forward progress for tasks dispatched to this dispatcher until
  /// Ready returns true.
  ///
  /// Called by callAsyncAndBlockCurrentThread on the thread that called it,
  /// after Op has been called. That may be any thread, including threads that
  /// this dispatcher does not own, and the caller may be holding locks (e.g.
  /// inside a synchronous API such as dlopen). Once ensureProgressUntil
  /// returns, the calling thread blocks until the result is available.
  ///
  /// Implementations may either:
  ///   - run tasks on the calling thread until Ready returns true (e.g.
  ///     single-threaded dispatchers), or
  ///   - arrange for progress to be made elsewhere and return immediately
  ///     (e.g. a thread pool can spawn a compensating thread if the calling
  ///     thread is one of its own, and need do nothing otherwise).
  ///
  /// Ready may already return true on entry (e.g. if Op completed
  /// synchronously), so implementations should check it before doing any
  /// work, in particular before spawning a thread. Once Ready returns true it
  /// will continue to return true.
  ///
  /// Ready is thread-safe and shares ownership of the state it checks, so it
  /// may be called from any thread, and may be retained (e.g. by a compensating
  /// thread) after ensureProgressUntil and callAsyncAndBlockCurrentThread have
  /// returned. Ready is cheap, non-blocking, and acquires no locks, so
  /// implementations may call it while holding their own internal locks.
  virtual void ensureProgressUntil(
      move_only_function<bool() const noexcept> Ready) noexcept = 0;
};

} // End namespace orc_rt

#endif // ORC_RT_BEDROCK_TASKDISPATCHER_H
