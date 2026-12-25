//===- QueueingTaskDispatcherTest.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/QueueingTaskDispatcher.h"
#include "orc-rt/bedrock/CallAsyncAndBlockCurrentThread.h"
#include "orc-rt/bedrock/TaskDispatcher.h"
#include "gtest/gtest.h"

#include <cstdint>
#include <thread>
#include <vector>

using namespace orc_rt;

namespace {

// Log of task ids, in the order the tasks ran. Tasks record their own id here
// when run, letting tests observe both whether and in what order tasks ran.
static std::vector<uint64_t> *RecordingLog = nullptr;

class QueueingTaskDispatcherTest : public ::testing::Test {
protected:
  void SetUp() override { RecordingLog = &Log; }
  void TearDown() override { RecordingLog = nullptr; }

  // Build a task that records the given id in the log when run.
  static Task recordingTask(uint64_t Id) {
    return [Id]() { RecordingLog->push_back(Id); };
  }

  std::vector<uint64_t> Log;
  QueueingTaskDispatcher<>::WorkQueue Q;
};

TEST_F(QueueingTaskDispatcherTest, EnqueueDoesNotRunImmediately) {
  QueueingTaskDispatcher<> R(Q);
  R.dispatch(recordingTask(0));
  EXPECT_EQ(Log.size(), 0u) << "Enqueue should not run the task";
  // Pop initial task.
  EXPECT_TRUE(Q.pop_back())
      << "At least one task should be sitting in the queue";
  EXPECT_FALSE(Q.pop_back())
      << "Exactly one task should have been sitting in the queue";
}

TEST_F(QueueingTaskDispatcherTest, RunFIFOUntilEmpty) {
  QueueingTaskDispatcher R(Q);
  for (uint64_t I = 0; I < 3; ++I)
    R.dispatch(recordingTask(I));

  QueueingTaskDispatcher<>::runFIFOUntilEmpty(Q);

  ASSERT_EQ(Log.size(), 3u);
  EXPECT_EQ(Log[0], 0u);
  EXPECT_EQ(Log[1], 1u);
  EXPECT_EQ(Log[2], 2u);
  EXPECT_FALSE(Q.pop_back()); // Expect queue to be empty.
}

TEST_F(QueueingTaskDispatcherTest, RunLIFOUntilEmpty) {
  QueueingTaskDispatcher R(Q);
  for (uint64_t I = 0; I < 3; ++I)
    R.dispatch(recordingTask(I));

  QueueingTaskDispatcher<>::runLIFOUntilEmpty(Q);

  ASSERT_EQ(Log.size(), 3u);
  EXPECT_EQ(Log[0], 2u);
  EXPECT_EQ(Log[1], 1u);
  EXPECT_EQ(Log[2], 0u);
  EXPECT_FALSE(Q.pop_back()); // Expect queue to be empty.
}

TEST_F(QueueingTaskDispatcherTest, DrainOnEmptyQueueIsNoOp) {
  // Both drain helpers should return immediately on an empty queue rather
  // than blocking.
  QueueingTaskDispatcher<>::runFIFOUntilEmpty(Q);
  QueueingTaskDispatcher<>::runLIFOUntilEmpty(Q);
  EXPECT_EQ(Log.size(), 0u);
}

TEST_F(QueueingTaskDispatcherTest, ShutdownDiscardsSubsequentDispatches) {
  // Tasks queued before shutdown stay in the queue for the caller to run;
  // tasks dispatched after shutdown are discarded.
  QueueingTaskDispatcher R(Q);
  R.dispatch(recordingTask(0));
  R.shutdown();
  R.dispatch(recordingTask(1));

  QueueingTaskDispatcher<>::runFIFOUntilEmpty(Q);

  ASSERT_EQ(Log.size(), 1u);
  EXPECT_EQ(Log[0], 0u);
}

TEST_F(QueueingTaskDispatcherTest, ClosedQueueDiscardsPushesButStillPops) {
  // After close(), push_back discards its argument, but values queued before
  // the close can still be popped from either end.
  Q.push_back(recordingTask(0));
  Q.push_back(recordingTask(1));
  Q.close();
  Q.push_back(recordingTask(2));

  auto Back = Q.pop_back();
  ASSERT_TRUE(Back);
  (*Back)();
  auto Front = Q.pop_front();
  ASSERT_TRUE(Front);
  (*Front)();
  EXPECT_FALSE(Q.pop_front()) << "Push after close should have been discarded";

  ASSERT_EQ(Log.size(), 2u);
  EXPECT_EQ(Log[0], 1u);
  EXPECT_EQ(Log[1], 0u);
}

TEST_F(QueueingTaskDispatcherTest, DrainPicksUpTasksEnqueuedDuringDrain) {
  // A task enqueued by a running task should also be drained in the same
  // runFIFOUntilEmpty call.
  QueueingTaskDispatcher R(Q);

  // The first task enqueues a second task from inside its body.
  R.dispatch([&]() {
    RecordingLog->push_back(0);
    R.dispatch(recordingTask(1));
  });

  QueueingTaskDispatcher<>::runFIFOUntilEmpty(Q);

  ASSERT_EQ(Log.size(), 2u);
  EXPECT_EQ(Log[0], 0u);
  EXPECT_EQ(Log[1], 1u);
}

TEST_F(QueueingTaskDispatcherTest, ConcurrentProducerAndDrainer) {
  // Verify that QueueingTaskDispatcher's default WorkQueue (SynchronizedDeque)
  // tolerates concurrent push from one thread and drain from another.
  //
  // A producer thread enqueues NumTasks tasks while the main thread spins
  // draining the queue. Once the producer has finished enqueueing, the main
  // thread joins it and then performs a final drain to pick up any tail of
  // tasks enqueued after its last loop iteration.
  constexpr uint64_t NumTasks = 1024;

  QueueingTaskDispatcher<> R(Q);

  std::thread Producer([&]() {
    for (uint64_t I = 0; I < NumTasks; ++I)
      R.dispatch(recordingTask(I));
  });

  // Drain concurrently with the producer. The drainer doesn't know when the
  // producer is done, so we just spin until the producer thread has joined
  // (after which a final drain will be definitive).
  while (Log.size() < NumTasks) {
    QueueingTaskDispatcher<>::runFIFOUntilEmpty(Q);
    std::this_thread::yield();
  }

  Producer.join();
  QueueingTaskDispatcher<>::runFIFOUntilEmpty(Q); // pick up any tail.

  ASSERT_EQ(Log.size(), NumTasks);
  // Producer enqueues in order 0..NumTasks; FIFO drain must observe the same
  // order. (Concurrent draining doesn't reorder per-producer enqueues for a
  // single producer.)
  for (uint64_t I = 0; I < NumTasks; ++I)
    EXPECT_EQ(Log[I], I);

  EXPECT_FALSE(Q.pop_back()) << "Queue should be empty after final drain";
}

using ReturnIntFn = move_only_function<void(int) noexcept>;

TEST_F(QueueingTaskDispatcherTest,
       CallAsyncAndBlockCurrentThreadSynchronousCompletionRunsNoTasks) {
  // If Op completes synchronously, the call should return without running any
  // queued tasks.
  QueueingTaskDispatcher R(Q);
  R.dispatch(recordingTask(0));

  int Result =
      callAsyncAndBlockCurrentThread(R, [](ReturnIntFn Return) { Return(42); });

  EXPECT_EQ(Result, 42);
  EXPECT_TRUE(Log.empty()) << "No tasks should have run";
  EXPECT_TRUE(Q.pop_front()) << "Task 0 should still be queued";
}

TEST_F(QueueingTaskDispatcherTest,
       CallAsyncAndBlockCurrentThreadDrainsUntilReady) {
  // ensureProgressUntil should run queued tasks in FIFO order on the calling
  // thread until the result is available, then stop, leaving later tasks in the
  // queue.
  QueueingTaskDispatcher R(Q);
  R.dispatch(recordingTask(0));

  int Result = callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn Return) {
    R.dispatch([Return = std::move(Return)]() mutable {
      RecordingLog->push_back(1);
      Return(42);
    });
    R.dispatch(recordingTask(2));
  });

  EXPECT_EQ(Result, 42);
  ASSERT_EQ(Log.size(), 2u);
  EXPECT_EQ(Log[0], 0u);
  EXPECT_EQ(Log[1], 1u);

  QueueingTaskDispatcher<>::runFIFOUntilEmpty(Q);
  ASSERT_EQ(Log.size(), 3u) << "Task 2 should have been left in the queue";
  EXPECT_EQ(Log[2], 2u);
}

TEST_F(QueueingTaskDispatcherTest,
       CallAsyncAndBlockCurrentThreadMultiStepCompletion) {
  // Completion may require a chain of tasks, each dispatched by the previous
  // one. ensureProgressUntil should keep draining until the chain completes.
  QueueingTaskDispatcher R(Q);

  int Result = callAsyncAndBlockCurrentThread(R, [&](ReturnIntFn Return) {
    R.dispatch([&R, Return = std::move(Return)]() mutable {
      R.dispatch([Return = std::move(Return)]() mutable { Return(42); });
    });
  });

  EXPECT_EQ(Result, 42);
  EXPECT_FALSE(Q.pop_front()) << "Queue should be empty";
}

TEST_F(QueueingTaskDispatcherTest, CallAsyncAndBlockCurrentThreadNested) {
  // A task run by ensureProgressUntil may itself call
  // callAsyncAndBlockCurrentThread. The nested call should drain the queue
  // until its own result is ready, after which the outer call should complete.
  QueueingTaskDispatcher R(Q);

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
  EXPECT_FALSE(Q.pop_front()) << "Queue should be empty";
}

} // namespace
