//===------- Offload API tests - when a queued copy accesses host memory --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A device's OL_DEVICE_INFO_QUEUED_COPY_HOST_ACCESS is a promise about when a
// copy enqueued on a queue reads or writes its host memory.  Hold a device to
// whatever it promises, with host functions on the same queue: one that fills
// the host memory ahead of a copy in, which sees the bytes only if it reads
// the host memory when it runs, and one that takes the host memory behind a
// copy out, which finds the bytes only if the copy has written them by then.
//
//===----------------------------------------------------------------------===//

#include "../common/Fixtures.hpp"
#include <OffloadAPI.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

namespace {

struct olMemcpyHostAccessTest : OffloadQueueTest {
  ol_queued_copy_host_access_t hostAccess() {
    ol_queued_copy_host_access_t Access =
        OL_QUEUED_COPY_HOST_ACCESS_UNSPECIFIED;
    if (olGetDeviceInfo(Device, OL_DEVICE_INFO_QUEUED_COPY_HOST_ACCESS,
                        sizeof(Access), &Access))
      return OL_QUEUED_COPY_HOST_ACCESS_UNSPECIFIED;
    return Access;
  }

  struct HostStepTy {
    char *Dst;
    const char *Src;
    size_t Size;
    bool Slow;
  };

  /// Copy \p Step.Src to \p Step.Dst on the host, as a step of the queue.
  ol_result_t enqueueHostCopy(HostStepTy &Step) {
    return olLaunchHostFunction(
        Queue,
        [](void *Data) {
          auto *Step = static_cast<HostStepTy *>(Data);
          // Slow, so that it has not run by the time what follows it on the
          // queue is enqueued.
          if (Step->Slow)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
          std::memcpy(Step->Dst, Step->Src, Step->Size);
        },
        &Step);
  }

  /// Whether copies of \p Size bytes to and from host memory, registered or
  /// not, access it in the order of the queue.
  void copyInOrder(size_t Size, bool Register, bool &InOrder, bool &OutOrder) {
    std::vector<char> Pattern(Size), HostBuf(Size, 0), Result(Size, 0),
        Taken(Size, 0);
    for (size_t I = 0; I < Size; ++I)
      Pattern[I] = static_cast<char>(I * 7 + 1);

    void *Dev = nullptr;
    ASSERT_SUCCESS(
        olMemAlloc(Context, Device, OL_ALLOC_TYPE_DEVICE, Size, &Dev));
    ASSERT_SUCCESS(
        olMemcpy(nullptr, Dev, Device, Result.data(), nullptr, Size));

    void *Pinned = nullptr;
    if (Register)
      ASSERT_SUCCESS(olMemRegister(Device, HostBuf.data(), Size,
                                   OL_MEMORY_REGISTER_FLAG_LOCK_MEMORY,
                                   &Pinned));

    // The host memory is filled, slowly, and then copied in.
    HostStepTy Fill{HostBuf.data(), Pattern.data(), Size, /*Slow=*/true};
    ASSERT_SUCCESS(enqueueHostCopy(Fill));
    ASSERT_SUCCESS(olMemcpy(Queue, Dev, Device, HostBuf.data(), nullptr, Size));
    ASSERT_SUCCESS(olSyncQueue(Queue));
    ASSERT_SUCCESS(
        olMemcpy(nullptr, Result.data(), nullptr, Dev, Device, Size));
    InOrder = Result == Pattern;

    // The host memory is cleared, slowly, copied out to, and then taken.
    ASSERT_SUCCESS(
        olMemcpy(nullptr, Dev, Device, Pattern.data(), nullptr, Size));
    std::vector<char> Zero(Size, 0);
    HostStepTy Clear{HostBuf.data(), Zero.data(), Size, /*Slow=*/true};
    HostStepTy Take{Taken.data(), HostBuf.data(), Size, /*Slow=*/false};
    ASSERT_SUCCESS(enqueueHostCopy(Clear));
    ASSERT_SUCCESS(olMemcpy(Queue, HostBuf.data(), nullptr, Dev, Device, Size));
    ASSERT_SUCCESS(enqueueHostCopy(Take));
    ASSERT_SUCCESS(olSyncQueue(Queue));
    OutOrder = Taken == Pattern;

    if (Register)
      ASSERT_SUCCESS(olMemUnregister(Device, HostBuf.data(),
                                     OL_MEMORY_REGISTER_FLAG_UNLOCK_MEMORY));
    ASSERT_SUCCESS(olMemFree(Context, Dev));
  }

  void check(bool Register) {
    // Small enough and large enough to be either side of any threshold a
    // device has for copying differently.
    for (size_t Size : {size_t(4096), size_t(256) << 10, size_t(8) << 20}) {
      bool InOrder = false, OutOrder = false;
      RETURN_ON_FATAL_FAILURE(copyInOrder(Size, Register, InOrder, OutOrder));
      EXPECT_TRUE(InOrder) << "a copy in of " << Size
                           << " bytes read its host memory before the step "
                              "ahead of it on the queue had run";
      EXPECT_TRUE(OutOrder) << "a copy out of " << Size
                            << " bytes had not written its host memory when "
                               "the step behind it on the queue ran";
    }
  }
};
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olMemcpyHostAccessTest);

} // namespace

TEST_P(olMemcpyHostAccessTest, RegisteredMemoryIsAccessedInOrder) {
  if (hostAccess() == OL_QUEUED_COPY_HOST_ACCESS_UNSPECIFIED)
    GTEST_SKIP() << "Device makes no promise";
  check(/*Register=*/true);
}

TEST_P(olMemcpyHostAccessTest, AnyMemoryIsAccessedInOrder) {
  if (hostAccess() != OL_QUEUED_COPY_HOST_ACCESS_ALWAYS)
    GTEST_SKIP() << "Device makes no promise for unregistered memory";
  check(/*Register=*/false);
}
