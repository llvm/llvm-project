//===------- Offload API tests - olGetEventElapsedTime --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../common/Fixtures.hpp"
#include "llvm/Support/MemoryBuffer.h"
#include <OffloadAPI.h>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

namespace {

struct olGetEventElapsedTimeTest : OffloadQueueTest {
  void SetUp() override {
    RETURN_ON_FATAL_FAILURE(OffloadQueueTest::SetUp());
    SKIP_KNOWN_FAILURE(LevelZero{"unsupported feature"});

    ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
    ASSERT_SUCCESS(olCreateProgram(Context, Device, DeviceBin->getBufferStart(),
                                   DeviceBin->getBufferSize(), &Program));
    ASSERT_SUCCESS(olGetSymbol(Program, "foo", OL_SYMBOL_KIND_KERNEL, &Kernel));

    LaunchArgs.Dimensions = 1;
    LaunchArgs.GroupSize = {64, 1, 1};
    LaunchArgs.NumGroups = {1, 1, 1};
    LaunchArgs.DynSharedMemory = 0;

    ASSERT_SUCCESS(olMemAlloc(Context, Device, OL_ALLOC_TYPE_MANAGED,
                              LaunchArgs.GroupSize.x * sizeof(uint32_t), &Mem));
  }

  void TearDown() override {
    if (Mem)
      ASSERT_SUCCESS(olMemFree(Context, Mem));
    if (Program)
      ASSERT_SUCCESS(olDestroyProgram(Program));
    RETURN_ON_FATAL_FAILURE(OffloadQueueTest::TearDown());
  }

  void launchFoo() {
    void *ArgPtrs[] = {&Mem};
    size_t ArgSizes[] = {sizeof(Mem)};

    ASSERT_SUCCESS(olLaunchKernel(Queue, Device, Kernel, &LaunchArgs, nullptr,
                                  1, ArgPtrs, ArgSizes));
  }

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ol_program_handle_t Program = nullptr;
  ol_symbol_handle_t Kernel = nullptr;
  ol_kernel_launch_size_args_t LaunchArgs{};
  void *Mem = nullptr;
};

OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olGetEventElapsedTimeTest);

TEST_P(olGetEventElapsedTimeTest, Success) {
  ol_event_handle_t StartEvent = nullptr;
  ol_event_handle_t EndEvent = nullptr;

  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &StartEvent));
  ASSERT_NE(StartEvent, nullptr);

  launchFoo();

  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &EndEvent));
  ASSERT_NE(EndEvent, nullptr);

  ASSERT_SUCCESS(olSyncEvent(EndEvent));

  float ElapsedTime = -1.0f;

  ASSERT_SUCCESS(olGetEventElapsedTime(StartEvent, EndEvent, &ElapsedTime));
  ASSERT_GE(ElapsedTime, 0.0f);

  ASSERT_SUCCESS(olDestroyEvent(StartEvent));
  ASSERT_SUCCESS(olDestroyEvent(EndEvent));
}

TEST_P(olGetEventElapsedTimeTest, SuccessMultipleCalls) {
  ol_event_handle_t StartEvent = nullptr;
  ol_event_handle_t EndEvent = nullptr;

  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &StartEvent));
  ASSERT_NE(StartEvent, nullptr);

  launchFoo();

  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &EndEvent));
  ASSERT_NE(EndEvent, nullptr);

  ASSERT_SUCCESS(olSyncEvent(EndEvent));

  float ElapsedTimeA = -1.0f;
  float ElapsedTimeB = -1.0f;

  ASSERT_SUCCESS(olGetEventElapsedTime(StartEvent, EndEvent, &ElapsedTimeA));
  ASSERT_SUCCESS(olGetEventElapsedTime(StartEvent, EndEvent, &ElapsedTimeB));

  ASSERT_GE(ElapsedTimeA, 0.0f);
  ASSERT_GE(ElapsedTimeB, 0.0f);

  ASSERT_SUCCESS(olDestroyEvent(StartEvent));
  ASSERT_SUCCESS(olDestroyEvent(EndEvent));
}

TEST_P(olGetEventElapsedTimeTest, InvalidNullStartEvent) {
  ol_event_handle_t EndEvent = nullptr;
  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &EndEvent));

  float ElapsedTime = 0.0f;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olGetEventElapsedTime(nullptr, EndEvent, &ElapsedTime));

  ASSERT_SUCCESS(olDestroyEvent(EndEvent));
}

TEST_P(olGetEventElapsedTimeTest, InvalidNullEndEvent) {
  ol_event_handle_t StartEvent = nullptr;
  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &StartEvent));

  float ElapsedTime = 0.0f;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olGetEventElapsedTime(StartEvent, nullptr, &ElapsedTime));

  ASSERT_SUCCESS(olDestroyEvent(StartEvent));
}

TEST_P(olGetEventElapsedTimeTest, InvalidNullElapsedTime) {
  ol_event_handle_t StartEvent = nullptr;
  ol_event_handle_t EndEvent = nullptr;

  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &StartEvent));
  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &EndEvent));

  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olGetEventElapsedTime(StartEvent, EndEvent, nullptr));

  ASSERT_SUCCESS(olDestroyEvent(StartEvent));
  ASSERT_SUCCESS(olDestroyEvent(EndEvent));
}

// A failed olGetEventElapsedTime does not write the output.
TEST_P(olGetEventElapsedTimeTest, InvalidNonProfilingEvent) {
  ol_event_handle_t StartEvent = nullptr;
  ol_event_handle_t EndEvent = nullptr;

  ASSERT_SUCCESS(olCreateEvent(Queue, OL_EVENT_FLAGS_NONE, &StartEvent));
  launchFoo();
  ASSERT_SUCCESS(olCreateEvent(Queue, OL_EVENT_FLAGS_NONE, &EndEvent));

  ASSERT_SUCCESS(olSyncEvent(EndEvent));

  float ElapsedTime = -1.0f;
  ASSERT_ERROR(OL_ERRC_INVALID_ARGUMENT,
               olGetEventElapsedTime(StartEvent, EndEvent, &ElapsedTime));
  ASSERT_EQ(ElapsedTime, -1.0f);

  ASSERT_SUCCESS(olDestroyEvent(StartEvent));
  ASSERT_SUCCESS(olDestroyEvent(EndEvent));
}

// Both events must be created with OL_EVENT_FLAGS_ENABLE_PROFILING; one is
// not enough.
TEST_P(olGetEventElapsedTimeTest, InvalidOneNonProfilingEvent) {
  ol_event_handle_t ProfilingEvent = nullptr;
  ol_event_handle_t PlainEvent = nullptr;

  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &ProfilingEvent));
  ASSERT_SUCCESS(olCreateEvent(Queue, OL_EVENT_FLAGS_NONE, &PlainEvent));
  ASSERT_SUCCESS(olSyncEvent(PlainEvent));

  float ElapsedTime = 0.0f;
  ASSERT_ERROR(OL_ERRC_INVALID_ARGUMENT,
               olGetEventElapsedTime(ProfilingEvent, PlainEvent, &ElapsedTime));
  ASSERT_ERROR(OL_ERRC_INVALID_ARGUMENT,
               olGetEventElapsedTime(PlainEvent, ProfilingEvent, &ElapsedTime));

  ASSERT_SUCCESS(olDestroyEvent(ProfilingEvent));
  ASSERT_SUCCESS(olDestroyEvent(PlainEvent));
}

// Events created on queues of different devices are rejected.
TEST_P(olGetEventElapsedTimeTest, InvalidDifferentDevices) {
  if (Device == Host)
    GTEST_SKIP() << "Needs a device other than the host";

  ol_context_handle_t HostContext = nullptr;
  ASSERT_SUCCESS(olCreateContext(1, &Host, &HostContext));
  ol_queue_handle_t HostQueue = nullptr;
  ASSERT_SUCCESS(olCreateQueue(HostContext, Host, &HostQueue));

  ol_event_handle_t StartEvent = nullptr;
  ol_event_handle_t EndEvent = nullptr;
  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &StartEvent));
  ASSERT_SUCCESS(
      olCreateEvent(HostQueue, OL_EVENT_FLAGS_ENABLE_PROFILING, &EndEvent));
  ASSERT_SUCCESS(olSyncEvent(StartEvent));
  ASSERT_SUCCESS(olSyncEvent(EndEvent));

  float ElapsedTime = 0.0f;
  ASSERT_ERROR(OL_ERRC_INVALID_DEVICE,
               olGetEventElapsedTime(StartEvent, EndEvent, &ElapsedTime));

  ASSERT_SUCCESS(olDestroyEvent(StartEvent));
  ASSERT_SUCCESS(olDestroyEvent(EndEvent));
  ASSERT_SUCCESS(olDestroyQueue(HostQueue));
  ASSERT_SUCCESS(olDestroyContext(HostContext));
}

// The elapsed time between an event and itself is 0.
TEST_P(olGetEventElapsedTimeTest, SuccessSameEvent) {
  ol_event_handle_t Event = nullptr;
  ASSERT_SUCCESS(olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &Event));
  ASSERT_SUCCESS(olSyncEvent(Event));

  float ElapsedTime = -1.0f;
  ASSERT_SUCCESS(olGetEventElapsedTime(Event, Event, &ElapsedTime));
  ASSERT_EQ(ElapsedTime, 0.0f);

  ASSERT_SUCCESS(olDestroyEvent(Event));
}

// The events may be created on different queues of the same device.
TEST_P(olGetEventElapsedTimeTest, SuccessDifferentQueues) {
  ol_queue_handle_t OtherQueue = nullptr;
  ASSERT_SUCCESS(olCreateQueue(Context, Device, &OtherQueue));

  ol_event_handle_t StartEvent = nullptr;
  ol_event_handle_t EndEvent = nullptr;
  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &StartEvent));
  ASSERT_SUCCESS(olSyncEvent(StartEvent));
  ASSERT_SUCCESS(
      olCreateEvent(OtherQueue, OL_EVENT_FLAGS_ENABLE_PROFILING, &EndEvent));
  ASSERT_SUCCESS(olSyncEvent(EndEvent));

  float ElapsedTime = -1.0f;
  ASSERT_SUCCESS(olGetEventElapsedTime(StartEvent, EndEvent, &ElapsedTime));
  ASSERT_GE(ElapsedTime, 0.0f);

  ASSERT_SUCCESS(olDestroyEvent(StartEvent));
  ASSERT_SUCCESS(olDestroyEvent(EndEvent));
  ASSERT_SUCCESS(olDestroyQueue(OtherQueue));
}

// olGetEventElapsedTime is thread safe, including concurrent calls on the same
// events.
TEST_P(olGetEventElapsedTimeTest, ConcurrentSameEvents) {
  constexpr size_t NumThreads = 4;
  ol_event_handle_t StartEvent = nullptr;
  ol_event_handle_t EndEvent = nullptr;

  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &StartEvent));
  launchFoo();
  ASSERT_SUCCESS(
      olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &EndEvent));
  ASSERT_SUCCESS(olSyncEvent(EndEvent));

  struct Result {
    ol_result_t Res = nullptr;
    float ElapsedTime = -1.0f;
  };
  std::vector<Result> Results(NumThreads);
  std::vector<std::thread> Threads;
  for (size_t I = 0; I < NumThreads; ++I)
    Threads.emplace_back([&, I] {
      Result &R = Results[I];
      for (int Iter = 0; Iter < 100; ++Iter)
        if ((R.Res =
                 olGetEventElapsedTime(StartEvent, EndEvent, &R.ElapsedTime)))
          return;
    });
  for (std::thread &T : Threads)
    T.join();

  for (const Result &R : Results) {
    ASSERT_SUCCESS(R.Res);
    ASSERT_GE(R.ElapsedTime, 0.0f);
  }

  ASSERT_SUCCESS(olDestroyEvent(StartEvent));
  ASSERT_SUCCESS(olDestroyEvent(EndEvent));
}

} // namespace
