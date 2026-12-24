//===- ThreadPoolTaskDispatcherTest.cpp -----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/ThreadPoolTaskDispatcher.h"
#include "orc-rt/bedrock/CallAsyncAndBlockCurrentThread.h"
#include "orc-rt/bedrock/TaskDispatcher.h"
#include "gtest/gtest.h"

#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <vector>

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

using ReturnIntFn = move_only_function<void(int) noexcept>;

TEST(ThreadPoolTaskDispatcherTest,
     CallAsyncAndBlockCurrentThreadFromClientThread) {
  // Call from a client thread (e.g. a user thread calling dlopen). The result
  // is delivered by a task run by the pool, and no compensation thread is
  // needed.
  ThreadPoolTaskDispatcher R(1);

  int Result = callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn Return) {
    R.dispatch([Return = std::move(Return)]() mutable { Return(42); });
  });

  EXPECT_EQ(Result, 42);
  R.shutdown();
}

TEST(ThreadPoolTaskDispatcherTest,
     CallAsyncAndBlockCurrentThreadFromOnlyWorker) {
  // Call from the pool's only worker thread. The result is delivered by a task
  // dispatched to the same pool, so the dispatcher must make progress on that
  // task while the worker is blocked.
  std::promise<int> OuterResult;
  auto OuterResultF = OuterResult.get_future();

  ThreadPoolTaskDispatcher R(1);
  R.dispatch([&]() {
    OuterResult.set_value(
        callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn Return) {
          R.dispatch([Return = std::move(Return)]() mutable { Return(42); });
        }));
  });

  EXPECT_EQ(OuterResultF.get(), 42);
  R.shutdown();
}

TEST(ThreadPoolTaskDispatcherTest,
     CallAsyncAndBlockCurrentThreadSynchronousCompletion) {
  // Op completes synchronously, so the call should return without needing any
  // pool task to run.
  ThreadPoolTaskDispatcher R(1);

  int Result =
      callAsyncAndBlockCurrentThread(R, [](ReturnIntFn Return) { Return(42); });

  EXPECT_EQ(Result, 42);
  R.shutdown();
}

TEST(ThreadPoolTaskDispatcherTest, CallAsyncAndBlockCurrentThreadNested) {
  // A task run by a compensation thread may itself call
  // callAsyncAndBlockCurrentThread. The compensation thread is a pool thread,
  // so it must be compensated for in turn. The outer call is made from the
  // pool's only worker so that the inner call runs on a compensation thread.
  // (See CallAsyncAndBlockCurrentThreadNestedFromClientThread for the
  // client-thread variant.)
  std::promise<int> OuterResult;
  auto OuterResultF = OuterResult.get_future();

  ThreadPoolTaskDispatcher R(1);
  R.dispatch([&]() {
    OuterResult.set_value(
        callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn OuterReturn) {
          R.dispatch([&R, OuterReturn = std::move(OuterReturn)]() mutable {
            int Inner =
                callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn InnerReturn) {
                  R.dispatch([InnerReturn = std::move(InnerReturn)]() mutable {
                    InnerReturn(41);
                  });
                });
            OuterReturn(Inner + 1);
          });
        }));
  });

  EXPECT_EQ(OuterResultF.get(), 42);
  R.shutdown();
}

// Counts exits of threads that have called armThreadExitCounter. Thread-local
// destructors run before a thread terminates, so once a thread has been
// joined its exit has been counted. The sleep widens the window between a
// thread finishing its work and terminating, so that a shutdown that doesn't
// wait for termination is caught reliably. It cannot cause spurious failures:
// a shutdown that joins waits for it.
std::atomic<size_t> NumArmedThreadExits = 0;
struct ThreadExitCounter {
  bool Armed = false;
  ~ThreadExitCounter() {
    if (Armed) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      ++NumArmedThreadExits;
    }
  }
};
thread_local ThreadExitCounter TLThreadExitCounter;
void armThreadExitCounter() { TLThreadExitCounter.Armed = true; }

TEST(ThreadPoolTaskDispatcherTest, ShutdownJoinsCompensationThreads) {
  // shutdown() should not return until all compensation threads have exited.
  // Use the nested pattern above to get two compensation threads (the outer
  // call blocks the pool's only worker, and the inner call blocks the first
  // compensation thread), and have each one arm the exit counter from the task
  // it runs.
  NumArmedThreadExits = 0;
  std::promise<int> OuterResult;
  auto OuterResultF = OuterResult.get_future();

  ThreadPoolTaskDispatcher R(1);
  R.dispatch([&]() {
    OuterResult.set_value(
        callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn OuterReturn) {
          R.dispatch([&R, OuterReturn = std::move(OuterReturn)]() mutable {
            armThreadExitCounter();
            int Inner =
                callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn InnerReturn) {
                  R.dispatch([InnerReturn = std::move(InnerReturn)]() mutable {
                    armThreadExitCounter();
                    InnerReturn(41);
                  });
                });
            OuterReturn(Inner + 1);
          });
        }));
  });

  EXPECT_EQ(OuterResultF.get(), 42);
  R.shutdown();
  EXPECT_EQ(NumArmedThreadExits, 2U)
      << "Both compensation threads should have exited by the time shutdown "
         "returns";
}

TEST(ThreadPoolTaskDispatcherTest,
     CallAsyncAndBlockCurrentThreadExternalCompletionFromWorker) {
  // Called from a worker, with the result delivered by a thread outside the
  // pool, so a compensation thread may be left waiting for work after the
  // result is ready. Tasks dispatched afterwards must still run (whichever
  // thread is woken), and shutdown must wake and wait for the lingering
  // compensation thread. (See
  // CallAsyncAndBlockCurrentThreadExternalCompletionFromClientThread for the
  // client-thread variant.)
  std::promise<ReturnIntFn> ReturnP;
  auto ReturnF = ReturnP.get_future();
  std::promise<int> OuterResult;
  auto OuterResultF = OuterResult.get_future();
  std::promise<void> LaterTaskRan;
  auto LaterTaskRanF = LaterTaskRan.get_future();

  ThreadPoolTaskDispatcher R(2);
  R.dispatch([&]() {
    OuterResult.set_value(callAsyncAndBlockCurrentThread(
        R, [&](ReturnIntFn Return) { ReturnP.set_value(std::move(Return)); }));
  });

  ReturnF.get()(42);
  EXPECT_EQ(OuterResultF.get(), 42);

  R.dispatch([&]() { LaterTaskRan.set_value(); });
  EXPECT_EQ(LaterTaskRanF.wait_for(std::chrono::seconds(10)),
            std::future_status::ready)
      << "Task dispatched after external completion did not run";

  R.shutdown();
}

TEST(ThreadPoolTaskDispatcherTest,
     CallAsyncAndBlockCurrentThreadNestedFromClientThread) {
  // A client thread's call leads to a task that itself calls
  // callAsyncAndBlockCurrentThread (e.g. dlopen of a library whose loading
  // requires a further synchronous result). The inner call is made from the
  // pool's only worker, so it must be compensated for.
  ThreadPoolTaskDispatcher R(1);

  int Result = callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn OuterReturn) {
    R.dispatch([&R, OuterReturn = std::move(OuterReturn)]() mutable {
      int Inner =
          callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn InnerReturn) {
            R.dispatch([InnerReturn = std::move(InnerReturn)]() mutable {
              InnerReturn(41);
            });
          });
      OuterReturn(Inner + 1);
    });
  });

  EXPECT_EQ(Result, 42);
  R.shutdown();
}

TEST(ThreadPoolTaskDispatcherTest,
     CallAsyncAndBlockCurrentThreadExternalCompletionFromClientThread) {
  // Called from a client thread, with the result delivered by another thread
  // outside the pool. The pool is not involved at all.
  ThreadPoolTaskDispatcher R(1);
  std::thread Completer;

  int Result = callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn Return) {
    Completer =
        std::thread([Return = std::move(Return)]() mutable { Return(42); });
  });

  Completer.join();
  EXPECT_EQ(Result, 42);
  R.shutdown();
}

TEST(ThreadPoolTaskDispatcherTest,
     CallAsyncAndBlockCurrentThreadConcurrentClientThreads) {
  // Several client threads (e.g. concurrent dlopen calls) call
  // callAsyncAndBlockCurrentThread at once, sharing a pool with fewer workers
  // than callers. Each should receive its own result.
  constexpr int NumClients = 8;
  ThreadPoolTaskDispatcher R(2);

  std::vector<std::thread> Clients;
  std::vector<int> Results(NumClients, -1);
  for (int I = 0; I != NumClients; ++I)
    Clients.emplace_back([&, I]() {
      Results[I] = callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn Return) {
        R.dispatch(
            [I, Return = std::move(Return)]() mutable { Return(I * 10); });
      });
    });

  for (auto &C : Clients)
    C.join();
  for (int I = 0; I != NumClients; ++I)
    EXPECT_EQ(Results[I], I * 10);
  R.shutdown();
}

} // namespace
