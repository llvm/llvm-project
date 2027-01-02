//===------- Offload API tests - olSyncQueue ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../common/Fixtures.hpp"
#include <OffloadAPI.h>
#include <atomic>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

using olSyncQueueTest = OffloadQueueTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olSyncQueueTest);

// olSyncQueue returns immediately if the queue has no pending work.
TEST_P(olSyncQueueTest, SuccessEmptyQueue) {
  ASSERT_SUCCESS(olSyncQueue(Queue));
}

TEST_P(olSyncQueueTest, InvalidNullHandle) {
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE, olSyncQueue(nullptr));
}

// olSyncQueue returns only after the work submitted before the call ran.
TEST_P(olSyncQueueTest, SuccessBlocksUntilWorkCompletes) {
  SKIP_IF_FORCE_SYNC_OPS();

  std::atomic<bool> Ran{false};
  ManuallyTriggeredTask Task;
  ASSERT_SUCCESS(Task.enqueue(Queue));
  ASSERT_SUCCESS(enqueueSetFlag(Queue, Ran));
  EXPECT_FALSE(Ran.load());

  // The task can only finish once another thread releases it.
  std::thread Releaser([&] { Task.release(); });
  ol_result_t Status = olSyncQueue(Queue);
  bool RanAtReturn = Ran.load();
  Releaser.join();
  ASSERT_SUCCESS(Status);
  EXPECT_TRUE(RanAtReturn);

  ASSERT_SUCCESS(olDestroyEvent(Task.CompleteEvent));
}

// A queue can be synced repeatedly and accepts more work afterwards.
TEST_P(olSyncQueueTest, SuccessQueueUsableAfterSync) {
  std::atomic<bool> Ran{false};
  ASSERT_SUCCESS(olSyncQueue(Queue));
  ASSERT_SUCCESS(olSyncQueue(Queue));
  ASSERT_SUCCESS(enqueueSetFlag(Queue, Ran));
  ASSERT_SUCCESS(olSyncQueue(Queue));
  EXPECT_TRUE(Ran.load());
  ASSERT_SUCCESS(olSyncQueue(Queue));
}

// olSyncQueue is thread safe, including concurrent calls on the same queue.
TEST_P(olSyncQueueTest, ConcurrentSyncSameQueue) {
  constexpr size_t NumThreads = 4;
  std::atomic<int> Count{0};
  // Submit work first so that the threads sync a queue that has been used.
  ASSERT_SUCCESS(olLaunchHostFunction(Queue, [](void *) {}, nullptr));
  ASSERT_SUCCESS(olSyncQueue(Queue));

  std::vector<ol_result_t> Results(NumThreads, nullptr);
  std::vector<std::thread> Threads;
  for (size_t I = 0; I < NumThreads; ++I)
    Threads.emplace_back([&, I] {
      for (int Iter = 0; Iter < 25; ++Iter) {
        if ((Results[I] = olLaunchHostFunction(
                 Queue,
                 [](void *Data) {
                   static_cast<std::atomic<int> *>(Data)->fetch_add(1);
                 },
                 &Count)))
          return;
        if ((Results[I] = olSyncQueue(Queue)))
          return;
      }
    });
  for (std::thread &T : Threads)
    T.join();

  for (ol_result_t Status : Results)
    ASSERT_SUCCESS(Status);
  ASSERT_SUCCESS(olSyncQueue(Queue));
  EXPECT_EQ(Count.load(), static_cast<int>(NumThreads) * 25);
}
