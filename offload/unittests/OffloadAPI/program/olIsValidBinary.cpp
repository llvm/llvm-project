//===------- Offload API tests - olIsValidBinary --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../common/Fixtures.hpp"
#include <OffloadAPI.h>
#include <gtest/gtest.h>
#include <memory>
#include <thread>
#include <vector>

using olIsValidBinaryTest = OffloadDeviceTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olIsValidBinaryTest);

TEST_P(olIsValidBinaryTest, Success) {

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  bool IsValid = false;
  ASSERT_SUCCESS(olIsValidBinary(Device, DeviceBin->getBufferStart(),
                                 DeviceBin->getBufferSize(), &IsValid));
  ASSERT_TRUE(IsValid);

  ASSERT_SUCCESS(
      olIsValidBinary(Device, DeviceBin->getBufferStart(), 0, &IsValid));
  ASSERT_FALSE(IsValid);
}

TEST_P(olIsValidBinaryTest, Invalid) {

  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));
  ASSERT_GE(DeviceBin->getBufferSize(), 0lu);

  bool IsValid = false;
  ASSERT_SUCCESS(
      olIsValidBinary(Device, DeviceBin->getBufferStart(), 0, &IsValid));
  ASSERT_FALSE(IsValid);
}

// With `ProgDataSize == 0` the call succeeds and `Valid` is false.
TEST_P(olIsValidBinaryTest, EmptyBinary) {
  // `ProgData` must still be non-NULL to pass the null-pointer validation.
  const char Data[] = "x";

  bool IsValid = true;
  ASSERT_SUCCESS(olIsValidBinary(Device, Data, 0, &IsValid));
  ASSERT_FALSE(IsValid);
}

TEST_P(olIsValidBinaryTest, NullPointer) {
  bool IsValid = false;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olIsValidBinary(Device, nullptr, 42, &IsValid));
  ASSERT_FALSE(IsValid);
}

// `Device` must not be NULL.
TEST_P(olIsValidBinaryTest, NullDevice) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));

  bool IsValid = false;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olIsValidBinary(nullptr, DeviceBin->getBufferStart(),
                               DeviceBin->getBufferSize(), &IsValid));
}

// `Valid` must not be NULL.
TEST_P(olIsValidBinaryTest, NullValid) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));

  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olIsValidBinary(Device, DeviceBin->getBufferStart(),
                               DeviceBin->getBufferSize(), nullptr));
}

// A malformed image is reported through `Valid`, and the call succeeds.
TEST_P(olIsValidBinaryTest, InvalidGarbageBinary) {
  const char Garbage[] = "not an offload binary";

  bool IsValid = true;
  ASSERT_SUCCESS(
      olIsValidBinary(Device, Garbage, sizeof(Garbage) - 1, &IsValid));
  ASSERT_FALSE(IsValid);
}

// An image that is incompatible with the device is reported through `Valid`,
// and the call succeeds.
TEST_P(olIsValidBinaryTest, InvalidForeignBinary) {
  ol_platform_backend_t Backend = getPlatformBackend();
  ol_platform_backend_t ForeignBackend = Backend == OL_PLATFORM_BACKEND_CUDA
                                             ? OL_PLATFORM_BACKEND_AMDGPU
                                             : OL_PLATFORM_BACKEND_CUDA;

  std::unique_ptr<llvm::MemoryBuffer> ForeignBin;
  if (!TestEnvironment::loadDeviceBinary("foo", Device, ForeignBin,
                                         ForeignBackend))
    GTEST_SKIP() << "No foreign-architecture binary was built.";

  bool IsValid = true;
  ASSERT_SUCCESS(olIsValidBinary(Device, ForeignBin->getBufferStart(),
                                 ForeignBin->getBufferSize(), &IsValid));
  ASSERT_FALSE(IsValid);
}

// olIsValidBinary is thread safe; concurrent calls return consistent results.
TEST_P(olIsValidBinaryTest, ConcurrentQueries) {
  std::unique_ptr<llvm::MemoryBuffer> DeviceBin;
  ASSERT_TRUE(TestEnvironment::loadDeviceBinary("foo", Device, DeviceBin));

  constexpr size_t NumThreads = 4;
  struct Result {
    ol_result_t Res = nullptr;
    bool Valid = true;
    bool Empty = false;
  };
  std::vector<Result> Results(NumThreads);
  std::vector<std::thread> Threads;
  for (size_t I = 0; I < NumThreads; ++I)
    Threads.emplace_back([&, I] {
      Result &R = Results[I];
      for (int Iter = 0; Iter < 100; ++Iter) {
        bool IsValid = false;
        R.Res = olIsValidBinary(Device, DeviceBin->getBufferStart(),
                                DeviceBin->getBufferSize(), &IsValid);
        if (R.Res)
          return;
        R.Valid &= IsValid;
        bool IsEmptyValid = true;
        R.Res = olIsValidBinary(Device, DeviceBin->getBufferStart(), 0,
                                &IsEmptyValid);
        if (R.Res)
          return;
        R.Empty |= IsEmptyValid;
      }
    });
  for (std::thread &T : Threads)
    T.join();

  for (const Result &R : Results) {
    ASSERT_SUCCESS(R.Res);
    ASSERT_TRUE(R.Valid);
    ASSERT_FALSE(R.Empty);
  }
}
