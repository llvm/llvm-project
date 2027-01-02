//===- ThreadPoolTaskDispatcher.cpp ---------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Contains the implementation of APIs in the
// orc-rt/bedrock/ThreadPoolTaskDispatcher.h header.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/ThreadPoolTaskDispatcher.h"

#include <algorithm>
#include <cassert>
#include <memory>
#include <utility>

namespace orc_rt {

/// The pool whose tasks the current thread runs (as a worker or compensation
/// thread), or null for threads outside any pool.
static thread_local const ThreadPoolTaskDispatcher *CurrentPool = nullptr;

ThreadPoolTaskDispatcher::ThreadPoolTaskDispatcher(size_t NumThreads) {
  Workers.reserve(NumThreads);
  for (size_t I = 0; I < NumThreads; ++I)
    Workers.emplace_back([this]() { workerLoop(); });
}

ThreadPoolTaskDispatcher::~ThreadPoolTaskDispatcher() {
  // A joinable worker means shutdown() was never called (or has not finished).
  assert(std::none_of(Workers.begin(), Workers.end(),
                      [](const std::thread &W) { return W.joinable(); }) &&
         "ThreadPoolTaskDispatcher destroyed without shutdown");
  assert(NumCompensationThreads == 0 &&
         "ThreadPoolTaskDispatcher destroyed with live compensation threads");
  assert(!LastExited.joinable() &&
         "ThreadPoolTaskDispatcher destroyed with an unjoined compensation "
         "thread");
}

void ThreadPoolTaskDispatcher::dispatch(Task T) {
  {
    std::scoped_lock<std::mutex> Lock(M);
    if (Stop)
      return;
    Pending.push_back(std::move(T));
  }
  CV.notify_one();
}

void ThreadPoolTaskDispatcher::shutdown() {
  assert(CurrentPool != this &&
         "ThreadPoolTaskDispatcher::shutdown called from a pool thread");
  {
    std::scoped_lock<std::mutex> Lock(M);
    if (Stop)
      return;
    Stop = true;
  }
  CV.notify_all();
  for (auto &Worker : Workers)
    Worker.join();

  // Wait for compensation threads to exit. Every compensation thread is spawned
  // (and counted) by a worker or by a live compensation thread, so once the
  // workers have been joined the count cannot rise from zero. Each compensation
  // thread exits once its result is ready, which the
  // callAsyncAndBlockCurrentThread contract guarantees has happened by the time
  // shutdown is called; any that were waiting for work have been woken by the
  // notify_all above.
  std::unique_lock<std::mutex> Lock(M);
  CV.wait(Lock, [this]() { return NumCompensationThreads == 0; });

  // Join the last compensation thread to exit. This transitively joins them
  // all, since each joins its predecessor before exiting.
  std::thread Last = std::move(LastExited);
  Lock.unlock();
  if (Last.joinable())
    Last.join();
}

template <typename StopWaitingFn>
Task ThreadPoolTaskDispatcher::takeNextTask(
    StopWaitingFn &&StopWaiting) noexcept {
  std::unique_lock<std::mutex> Lock(M);
  bool StoppedWaiting = false;
  CV.wait(Lock, [&]() {
    StoppedWaiting = StopWaiting();
    return StoppedWaiting || !Pending.empty() || Stop;
  });

  if (StoppedWaiting) {
    // We may have been woken by a dispatch's notify_one. If so, and we're not
    // going to take the task, pass the notification on so that the task
    // doesn't sit in Pending while the other threads sleep.
    bool Repost = !Pending.empty();
    Lock.unlock();
    if (Repost)
      CV.notify_one();
    return {};
  }

  if (Pending.empty()) {
    assert(Stop && "Woken with no pending work, but not stopped");
    return {};
  }

  auto T = std::move(Pending.back());
  Pending.pop_back();
  return T;
}

void ThreadPoolTaskDispatcher::ensureProgressUntil(
    move_only_function<bool() const noexcept> Ready) noexcept {
  // If Op completed synchronously there's nothing to compensate for.
  if (Ready())
    return;

  // A thread outside the pool blocking doesn't reduce the pool's capacity.
  if (CurrentPool != this)
    return;

  // The compensation thread needs its own handle so that it can hand it off
  // when it exits (see compensationLoop). We assign the handle under M and the
  // thread reads it under M, so the assignment happens-before the read even if
  // the thread finishes immediately.
  auto Self = std::make_unique<std::thread>();
  auto &SelfRef = *Self;
  std::scoped_lock<std::mutex> Lock(M);
  ++NumCompensationThreads;
  SelfRef =
      std::thread([this, Self = std::move(Self), Ready = std::move(Ready)]() {
        compensationLoop(Ready, *Self);
      });
}

void ThreadPoolTaskDispatcher::workerLoop() noexcept {
  CurrentPool = this;
  while (auto T = takeNextTask([]() { return false; }))
    T();
}

void ThreadPoolTaskDispatcher::compensationLoop(
    const move_only_function<bool() const noexcept> &Ready,
    std::thread &Self) noexcept {
  CurrentPool = this;
  while (auto T = takeNextTask(Ready))
    T();

  assert(Ready() &&
         "shutdown before callAsyncAndBlockCurrentThread result was ready");

  // Hand our own handle off to LastExited, taking the previous occupant (if
  // any) to join. Only shutdown waits for the count to reach zero, and only
  // after setting Stop. Notify while still holding M: once the count reaches
  // zero, shutdown may return and the dispatcher may be destroyed, so CV must
  // not be touched after M is released.
  std::thread Prev;
  {
    std::scoped_lock<std::mutex> Lock(M);
    Prev = std::exchange(LastExited, std::move(Self));
    if (--NumCompensationThreads == 0 && Stop)
      CV.notify_all();
  }

  // Touch no members from here on: shutdown may already be joining us. Prev has
  // already handed itself off, so it is only finishing its exit path (which
  // may include joining its own predecessor).
  if (Prev.joinable())
    Prev.join();
}

} // namespace orc_rt
