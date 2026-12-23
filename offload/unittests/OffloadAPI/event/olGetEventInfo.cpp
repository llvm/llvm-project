//===------- Offload API tests - olGetEventInfo ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <OffloadAPI.h>

#include "../common/Fixtures.hpp"

#include <thread>
#include <vector>

using olGetEventInfoTest = OffloadEventTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olGetEventInfoTest);

TEST_P(olGetEventInfoTest, SuccessQueue) {
  ol_queue_handle_t RetrievedQueue;
  ASSERT_SUCCESS(olGetEventInfo(Event, OL_EVENT_INFO_QUEUE,
                                sizeof(ol_queue_handle_t), &RetrievedQueue));
  ASSERT_EQ(Queue, RetrievedQueue);
}

TEST_P(olGetEventInfoTest, SuccessIsComplete) {
  bool Complete = false;
  while (!Complete) {
    ASSERT_SUCCESS(olGetEventInfo(Event, OL_EVENT_INFO_IS_COMPLETE,
                                  sizeof(Complete), &Complete));
  }
  ASSERT_EQ(Complete, true);
}

// IS_COMPLETE is false while the work submitted before the event is
// outstanding and true once that work has completed. The query does not wait
// for the event.
TEST_P(olGetEventInfoTest, SuccessIsCompleteWithPendingWork) {
  SKIP_IF_FORCE_SYNC_OPS();

  ManuallyTriggeredTask Task;
  ASSERT_SUCCESS(Task.enqueue(Queue));

  bool Complete = true;
  ASSERT_SUCCESS(olGetEventInfo(Task.CompleteEvent, OL_EVENT_INFO_IS_COMPLETE,
                                sizeof(Complete), &Complete));
  EXPECT_FALSE(Complete);

  ASSERT_SUCCESS(Task.trigger());
  ASSERT_SUCCESS(olGetEventInfo(Task.CompleteEvent, OL_EVENT_INFO_IS_COMPLETE,
                                sizeof(Complete), &Complete));
  EXPECT_TRUE(Complete);
  ASSERT_SUCCESS(olDestroyEvent(Task.CompleteEvent));
}

// QUEUE returns the queue that was passed to olCreateEvent, also when it is
// not the fixture's queue.
TEST_P(olGetEventInfoTest, SuccessSecondQueue) {
  ol_queue_handle_t OtherQueue = nullptr;
  ASSERT_SUCCESS(olCreateQueue(Context, Device, &OtherQueue));
  ol_event_handle_t OtherEvent = nullptr;
  ASSERT_SUCCESS(olCreateEvent(OtherQueue, OL_EVENT_FLAGS_NONE, &OtherEvent));

  ol_queue_handle_t Retrieved = nullptr;
  ASSERT_SUCCESS(olGetEventInfo(OtherEvent, OL_EVENT_INFO_QUEUE,
                                sizeof(Retrieved), &Retrieved));
  ASSERT_EQ(Retrieved, OtherQueue);
  ASSERT_NE(Retrieved, Queue);

  ASSERT_SUCCESS(olDestroyEvent(OtherEvent));
  ASSERT_SUCCESS(olDestroyQueue(OtherQueue));
}

// The size reported by olGetEventInfoSize and any larger size are accepted by
// olGetEventInfo and one byte less is rejected, for every property.
TEST_P(olGetEventInfoTest, SizeRoundTrip) {
  for (ol_event_info_t Prop :
       {OL_EVENT_INFO_QUEUE, OL_EVENT_INFO_IS_COMPLETE}) {
    SCOPED_TRACE(Prop);
    size_t Size = 0;
    ASSERT_SUCCESS(olGetEventInfoSize(Event, Prop, &Size));
    ASSERT_GT(Size, 0u);

    std::vector<char> Buffer(Size + 1);
    ASSERT_SUCCESS(olGetEventInfo(Event, Prop, Size, Buffer.data()));
    ASSERT_SUCCESS(olGetEventInfo(Event, Prop, Size + 1, Buffer.data()));
    ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
                 olGetEventInfo(Event, Prop, Size - 1, Buffer.data()));
  }
}

// olGetEventInfo is thread safe, including concurrent calls on the same event.
TEST_P(olGetEventInfoTest, ConcurrentQueries) {
  constexpr size_t NumThreads = 4;
  struct Result {
    ol_result_t Res = nullptr;
    ol_queue_handle_t Queue = nullptr;
    bool Complete = false;
  };
  std::vector<Result> Results(NumThreads);
  std::vector<std::thread> Threads;
  for (size_t I = 0; I < NumThreads; ++I)
    Threads.emplace_back([&, I] {
      Result &R = Results[I];
      for (int Iter = 0; Iter < 100; ++Iter) {
        R.Res = olGetEventInfo(Event, OL_EVENT_INFO_QUEUE, sizeof(R.Queue),
                               &R.Queue);
        if (R.Res)
          return;
        R.Res = olGetEventInfo(Event, OL_EVENT_INFO_IS_COMPLETE,
                               sizeof(R.Complete), &R.Complete);
        if (R.Res)
          return;
      }
    });
  for (std::thread &T : Threads)
    T.join();

  for (const Result &R : Results) {
    ASSERT_SUCCESS(R.Res);
    ASSERT_EQ(R.Queue, Queue);
    ASSERT_TRUE(R.Complete);
  }
}

TEST_P(olGetEventInfoTest, InvalidNullHandle) {
  ol_queue_handle_t RetrievedQueue;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olGetEventInfo(nullptr, OL_EVENT_INFO_QUEUE,
                              sizeof(RetrievedQueue), &RetrievedQueue));
}

TEST_P(olGetEventInfoTest, InvalidEventInfoEnumeration) {
  ol_queue_handle_t RetrievedQueue;
  ASSERT_ERROR(OL_ERRC_INVALID_ENUMERATION,
               olGetEventInfo(Event, OL_EVENT_INFO_FORCE_UINT32,
                              sizeof(RetrievedQueue), &RetrievedQueue));
}

TEST_P(olGetEventInfoTest, InvalidSizeZero) {
  ol_queue_handle_t RetrievedQueue;
  ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
               olGetEventInfo(Event, OL_EVENT_INFO_QUEUE, 0, &RetrievedQueue));
}

TEST_P(olGetEventInfoTest, InvalidSizeSmall) {
  ol_queue_handle_t RetrievedQueue;
  ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
               olGetEventInfo(Event, OL_EVENT_INFO_QUEUE,
                              sizeof(RetrievedQueue) - 1, &RetrievedQueue));
}

TEST_P(olGetEventInfoTest, InvalidNullPointerPropValue) {
  ol_queue_handle_t RetrievedQueue;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olGetEventInfo(Event, OL_EVENT_INFO_QUEUE,
                              sizeof(RetrievedQueue), nullptr));
}
