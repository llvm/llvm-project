//===------- Offload API tests - olWaitEvents -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../common/Fixtures.hpp"
#include <OffloadAPI.h>
#include <gtest/gtest.h>

struct olWaitEventsTest : OffloadProgramTest {
  void SetUp() override {
    RETURN_ON_FATAL_FAILURE(OffloadProgramTest::SetUpWith("sequence"));
    ASSERT_SUCCESS(
        olGetSymbol(Program, "sequence", OL_SYMBOL_KIND_KERNEL, &Kernel));
    LaunchArgs.Dimensions = 1;
    LaunchArgs.GroupSize = {1, 1, 1};
    LaunchArgs.NumGroups = {1, 1, 1};
    LaunchArgs.DynSharedMemory = 0;
  }

  void TearDown() override {
    RETURN_ON_FATAL_FAILURE(OffloadProgramTest::TearDown());
  }

  ol_symbol_handle_t Kernel = nullptr;
  ol_kernel_launch_size_args_t LaunchArgs{};
};
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olWaitEventsTest);

TEST_P(olWaitEventsTest, Success) {
  constexpr size_t NUM_KERNELS = 16;
  ol_queue_handle_t Queues[NUM_KERNELS];
  ol_event_handle_t Events[NUM_KERNELS];

  void *Mem;
  ASSERT_SUCCESS(olMemAlloc(Context, Device, OL_ALLOC_TYPE_MANAGED,
                            NUM_KERNELS * sizeof(uint32_t), &Mem));
  uint32_t Idx = 0;
  void *ArgPtrs[] = {&Idx, &Mem};
  size_t ArgSizes[] = {sizeof(Idx), sizeof(Mem)};

  for (size_t I = 0; I < NUM_KERNELS; I++) {
    Idx = I;

    ASSERT_SUCCESS(olCreateQueue(Context, Device, &Queues[I]));

    if (I > 0)
      ASSERT_SUCCESS(olWaitEvents(Queues[I], &Events[I - 1], 1));

    ASSERT_SUCCESS(olLaunchKernel(Queues[I], Device, Kernel, &LaunchArgs,
                                  nullptr, 2, ArgPtrs, ArgSizes));
    ASSERT_SUCCESS(olCreateEvent(Queues[I], OL_EVENT_FLAGS_NONE, &Events[I]));
  }

  ASSERT_SUCCESS(olSyncEvent(Events[NUM_KERNELS - 1]));

  uint32_t *Data = (uint32_t *)Mem;
  for (uint32_t i = 2; i < NUM_KERNELS; i++) {
    ASSERT_EQ(Data[i], Data[i - 1] + Data[i - 2]);
  }
}

TEST_P(olWaitEventsTest, SuccessSingleQueue) {
  constexpr size_t NUM_KERNELS = 16;
  ol_queue_handle_t Queue;
  ol_event_handle_t Events[NUM_KERNELS];

  ASSERT_SUCCESS(olCreateQueue(Context, Device, &Queue));

  void *Mem;
  ASSERT_SUCCESS(olMemAlloc(Context, Device, OL_ALLOC_TYPE_MANAGED,
                            NUM_KERNELS * sizeof(uint32_t), &Mem));
  uint32_t Idx = 0;
  void *ArgPtrs[] = {&Idx, &Mem};
  size_t ArgSizes[] = {sizeof(Idx), sizeof(Mem)};

  for (size_t I = 0; I < NUM_KERNELS; I++) {
    Idx = I;

    if (I > 0)
      ASSERT_SUCCESS(olWaitEvents(Queue, &Events[I - 1], 1));

    ASSERT_SUCCESS(olLaunchKernel(Queue, Device, Kernel, &LaunchArgs, nullptr,
                                  2, ArgPtrs, ArgSizes));
    ASSERT_SUCCESS(olCreateEvent(Queue, OL_EVENT_FLAGS_NONE, &Events[I]));
  }

  ASSERT_SUCCESS(olSyncEvent(Events[NUM_KERNELS - 1]));

  uint32_t *Data = (uint32_t *)Mem;
  for (uint32_t i = 2; i < NUM_KERNELS; i++) {
    ASSERT_EQ(Data[i], Data[i - 1] + Data[i - 2]);
  }
}

TEST_P(olWaitEventsTest, SuccessMultipleEvents) {
  constexpr size_t NUM_KERNELS = 16;
  ol_queue_handle_t Queues[NUM_KERNELS];
  ol_event_handle_t Events[NUM_KERNELS];

  void *Mem;
  ASSERT_SUCCESS(olMemAlloc(Context, Device, OL_ALLOC_TYPE_MANAGED,
                            NUM_KERNELS * sizeof(uint32_t), &Mem));
  uint32_t Idx = 0;
  void *ArgPtrs[] = {&Idx, &Mem};
  size_t ArgSizes[] = {sizeof(Idx), sizeof(Mem)};

  for (size_t I = 0; I < NUM_KERNELS; I++) {
    Idx = I;

    ASSERT_SUCCESS(olCreateQueue(Context, Device, &Queues[I]));

    if (I > 0)
      ASSERT_SUCCESS(olWaitEvents(Queues[I], Events, I));

    ASSERT_SUCCESS(olLaunchKernel(Queues[I], Device, Kernel, &LaunchArgs,
                                  nullptr, 2, ArgPtrs, ArgSizes));
    ASSERT_SUCCESS(olCreateEvent(Queues[I], OL_EVENT_FLAGS_NONE, &Events[I]));
  }

  ASSERT_SUCCESS(olSyncEvent(Events[NUM_KERNELS - 1]));

  uint32_t *Data = (uint32_t *)Mem;
  for (uint32_t i = 2; i < NUM_KERNELS; i++) {
    ASSERT_EQ(Data[i], Data[i - 1] + Data[i - 2]);
  }
}

TEST_P(olWaitEventsTest, SuccessPendingEvents) {
  SKIP_IF_FORCE_SYNC_OPS();

  // One queue waits for a set of events that are all still pending when it is
  // told to: each producer is held behind a host task until the wait has been
  // issued.  The set is large enough that a device which waits for several
  // events at a time needs more than one step.
  constexpr size_t NUM_PRODUCERS = 9;
  constexpr uint32_t SEED = 0x100;

  // Three words for each producer: a seed, the word the producer writes, and
  // their sum, written by the waiting queue.
  void *Mem;
  ASSERT_SUCCESS(olMemAlloc(Context, Device, OL_ALLOC_TYPE_MANAGED,
                            NUM_PRODUCERS * 3 * sizeof(uint32_t), &Mem));
  uint32_t *Data = (uint32_t *)Mem;
  for (size_t I = 0; I < NUM_PRODUCERS; I++) {
    Data[3 * I] = SEED;
    Data[3 * I + 1] = 0;
    Data[3 * I + 2] = 0;
  }

  ol_queue_handle_t GateQueue;
  ASSERT_SUCCESS(olCreateQueue(Context, Device, &GateQueue));
  ManuallyTriggeredTask Gate;
  ASSERT_SUCCESS(Gate.enqueue(GateQueue));

  uint32_t Idx = 0;
  void *Base = nullptr;
  void *ArgPtrs[] = {&Idx, &Base};
  size_t ArgSizes[] = {sizeof(Idx), sizeof(Base)};

  ol_queue_handle_t Queues[NUM_PRODUCERS];
  ol_event_handle_t Events[NUM_PRODUCERS];
  for (size_t I = 0; I < NUM_PRODUCERS; I++) {
    ASSERT_SUCCESS(olCreateQueue(Context, Device, &Queues[I]));
    ASSERT_SUCCESS(olWaitEvents(Queues[I], &Gate.CompleteEvent, 1));
    // sequence(1, Base) stores 1 to Base[1].
    Idx = 1;
    Base = &Data[3 * I];
    ASSERT_SUCCESS(olLaunchKernel(Queues[I], Device, Kernel, &LaunchArgs,
                                  nullptr, 2, ArgPtrs, ArgSizes));
    ASSERT_SUCCESS(olCreateEvent(Queues[I], OL_EVENT_FLAGS_NONE, &Events[I]));
  }

  ol_queue_handle_t Waiter;
  ASSERT_SUCCESS(olCreateQueue(Context, Device, &Waiter));
  ASSERT_SUCCESS(olWaitEvents(Waiter, Events, NUM_PRODUCERS));
  for (size_t I = 0; I < NUM_PRODUCERS; I++) {
    // sequence(2, Base) stores Base[0] + Base[1] to Base[2].
    Idx = 2;
    Base = &Data[3 * I];
    ASSERT_SUCCESS(olLaunchKernel(Waiter, Device, Kernel, &LaunchArgs, nullptr,
                                  2, ArgPtrs, ArgSizes));
  }

  ASSERT_SUCCESS(Gate.trigger());
  ASSERT_SUCCESS(olSyncQueue(Waiter));

  // A sum taken before its producer ran would be the seed alone.
  for (size_t I = 0; I < NUM_PRODUCERS; I++)
    ASSERT_EQ(Data[3 * I + 2], SEED + 1);

  ASSERT_SUCCESS(olDestroyQueue(Waiter));
  for (size_t I = 0; I < NUM_PRODUCERS; I++) {
    ASSERT_SUCCESS(olSyncQueue(Queues[I]));
    ASSERT_SUCCESS(olDestroyQueue(Queues[I]));
  }
  ASSERT_SUCCESS(olDestroyQueue(GateQueue));
  ASSERT_SUCCESS(olMemFree(Context, Mem));
}

TEST_P(olWaitEventsTest, InvalidNullQueue) {
  ol_event_handle_t Event;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE, olWaitEvents(nullptr, &Event, 1));
}

TEST_P(olWaitEventsTest, InvalidNullEvent) {
  ol_queue_handle_t Queue;
  ASSERT_SUCCESS(olCreateQueue(Context, Device, &Queue));
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER, olWaitEvents(Queue, nullptr, 1));
}

TEST_P(olWaitEventsTest, InvalidNullInnerEvent) {
  ol_queue_handle_t Queue;
  ASSERT_SUCCESS(olCreateQueue(Context, Device, &Queue));
  ol_event_handle_t Event = nullptr;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE, olWaitEvents(Queue, &Event, 1));
}
