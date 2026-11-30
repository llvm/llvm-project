//===- ThreadPoolTaskDispatcherTest.cpp -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/ThreadPoolTaskDispatcher.h"
#include "orc-rt/bedrock/TaskDispatcher.h"
#include "gtest/gtest.h"

#include <atomic>
#include <future>

using namespace orc_rt;

namespace {

TEST(ThreadPoolTaskDispatcherTest, NoTasks) {
  // Check that immediate shutdown and destruction work as expected.
  ThreadPoolTaskDispatcher R(1);
  R.shutdown();
}

#ifndef NDEBUG
TEST(ThreadPoolTaskDispatcherDeathTest, DestroyWithoutShutdown) {
  // Destroying a ThreadPoolTaskDispatcher without calling shutdown is a
  // contract violation.
  EXPECT_DEATH(
      { ThreadPoolTaskDispatcher R(1); },
      "ThreadPoolTaskDispatcher destroyed without shutdown");
}
#endif // NDEBUG

TEST(ThreadPoolTaskDispatcherTest, BasicTaskExecution) {
  // Smoke test: dispatch one task on a single-threaded pool, wait for it to
  // run, then shut the dispatcher down.
  std::promise<void> Done;
  std::future<void> DoneF = Done.get_future();

  {
    ThreadPoolTaskDispatcher R(1);
    R.dispatch([&]() { Done.set_value(); });
    DoneF.get();
    R.shutdown();
  }
}

TEST(ThreadPoolTaskDispatcherTest, SingleThreadMultipleTasks) {
  // Dispatch multiple tasks on a single-threaded pool. shutdown() drains all
  // pending tasks before the worker exits, so every task has run once
  // shutdown() returns.
  size_t NumTasksToRun = 10;
  std::atomic<size_t> TasksRun = 0;

  {
    ThreadPoolTaskDispatcher R(1);
    for (size_t I = 0; I != NumTasksToRun; ++I)
      R.dispatch([&]() { ++TasksRun; });
    R.shutdown();
    EXPECT_EQ(TasksRun, NumTasksToRun);
  }
}

TEST(ThreadPoolTaskDispatcherTest, DispatchAfterShutdownIsDiscarded) {
  // Tasks dispatched after shutdown() should be discarded, and repeated calls
  // to shutdown() should be no-ops.
  std::atomic<size_t> TasksRun = 0;

  ThreadPoolTaskDispatcher R(1);
  R.shutdown();
  R.dispatch([&]() { ++TasksRun; });
  R.shutdown();
  EXPECT_EQ(TasksRun, 0U);
}

struct ConcurrencyState {
  std::future<int> FInit;
  std::promise<int> P1;
  std::promise<int> P2;
  std::future<int> F1 = P1.get_future();
  std::future<int> F2 = P2.get_future();
  std::promise<int> PResult;
};

TEST(ThreadPoolTaskDispatcherTest, ConcurrentTasks) {
  // Check that tasks run concurrently when multiple workers are available.
  // Two tasks communicate values back and forth via futures; neither can
  // complete without the other having started. FResult.get() also serves as
  // the "all tasks have run" wait point before destruction.
  std::promise<int> PInit;
  ConcurrencyState State;
  State.FInit = PInit.get_future();
  std::future<int> FResult = State.PResult.get_future();

  int ExpectedValue = 42;

  {
    ThreadPoolTaskDispatcher R(2);
    R.dispatch([&]() {
      State.P1.set_value(State.FInit.get());
      State.PResult.set_value(State.F2.get());
    });
    R.dispatch([&]() { State.P2.set_value(State.F1.get()); });

    PInit.set_value(ExpectedValue);

    EXPECT_EQ(FResult.get(), ExpectedValue);
    R.shutdown();
  }
}

} // namespace
