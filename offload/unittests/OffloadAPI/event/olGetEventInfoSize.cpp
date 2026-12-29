//===------- Offload API tests - olGetEventInfoSize -----------------------===//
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

using olGetEventInfoSizeTest = OffloadEventTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olGetEventInfoSizeTest);

TEST_P(olGetEventInfoSizeTest, SuccessQueue) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetEventInfoSize(Event, OL_EVENT_INFO_QUEUE, &Size));
  ASSERT_EQ(Size, sizeof(ol_queue_handle_t));
}

TEST_P(olGetEventInfoSizeTest, SuccessIsComplete) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetEventInfoSize(Event, OL_EVENT_INFO_IS_COMPLETE, &Size));
  ASSERT_EQ(Size, sizeof(bool));
}

TEST_P(olGetEventInfoSizeTest, InvalidNullHandle) {
  size_t Size = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olGetEventInfoSize(nullptr, OL_EVENT_INFO_QUEUE, &Size));
}

TEST_P(olGetEventInfoSizeTest, InvalidEventInfoEnumeration) {
  size_t Size = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_ENUMERATION,
               olGetEventInfoSize(Event, OL_EVENT_INFO_FORCE_UINT32, &Size));
}

TEST_P(olGetEventInfoSizeTest, InvalidNullPointer) {
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olGetEventInfoSize(Event, OL_EVENT_INFO_QUEUE, nullptr));
}

// olGetEventInfoSize is thread safe; concurrent queries return the same sizes.
TEST_P(olGetEventInfoSizeTest, ConcurrentQueries) {
  constexpr size_t NumThreads = 4;
  struct Result {
    ol_result_t Res = nullptr;
    size_t QueueSize = 0;
    size_t IsCompleteSize = 0;
  };
  std::vector<Result> Results(NumThreads);
  std::vector<std::thread> Threads;
  for (size_t I = 0; I < NumThreads; ++I)
    Threads.emplace_back([&, I] {
      Result &R = Results[I];
      for (int Iter = 0; Iter < 100; ++Iter) {
        R.Res = olGetEventInfoSize(Event, OL_EVENT_INFO_QUEUE, &R.QueueSize);
        if (R.Res)
          return;
        R.Res = olGetEventInfoSize(Event, OL_EVENT_INFO_IS_COMPLETE,
                                   &R.IsCompleteSize);
        if (R.Res)
          return;
      }
    });
  for (std::thread &T : Threads)
    T.join();

  for (const Result &R : Results) {
    ASSERT_SUCCESS(R.Res);
    ASSERT_EQ(R.QueueSize, sizeof(ol_queue_handle_t));
    ASSERT_EQ(R.IsCompleteSize, sizeof(bool));
  }
}
