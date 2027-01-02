//===------- Offload API tests - olGetProgramInfo -------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../common/Fixtures.hpp"
#include <OffloadAPI.h>
#include <algorithm>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

using olGetProgramInfoTest = OffloadProgramTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olGetProgramInfoTest);

TEST_P(olGetProgramInfoTest, SuccessImageBase) {
  const void *Base = nullptr;
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_BASE,
                                  sizeof(Base), &Base));
  ASSERT_NE(Base, nullptr);
}

TEST_P(olGetProgramInfoTest, SuccessImageSize) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                  sizeof(Size), &Size));
  ASSERT_GT(Size, 0u);
}

TEST_P(olGetProgramInfoTest, SuccessImageIsReadable) {
  const void *Base = nullptr;
  size_t Size = 0;
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_BASE,
                                  sizeof(Base), &Base));
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                  sizeof(Size), &Size));
  // The image must stay valid as long as the program; touch every byte.
  const volatile char *Bytes = static_cast<const volatile char *>(Base);
  unsigned Sum = 0;
  for (size_t I = 0; I < Size; ++I)
    Sum += Bytes[I];
  (void)Sum;
}

TEST_P(olGetProgramInfoTest, InvalidNullHandle) {
  size_t Size = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olGetProgramInfo(nullptr, OL_PROGRAM_INFO_IMAGE_SIZE,
                                sizeof(Size), &Size));
}

TEST_P(olGetProgramInfoTest, InvalidProgramInfoEnumeration) {
  size_t Size = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_ENUMERATION,
               olGetProgramInfo(Program, OL_PROGRAM_INFO_FORCE_UINT32,
                                sizeof(Size), &Size));
}

TEST_P(olGetProgramInfoTest, InvalidSizeZero) {
  size_t Size = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
               olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE, 0, &Size));
}

TEST_P(olGetProgramInfoTest, InvalidSizeSmall) {
  size_t Size = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
               olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                sizeof(Size) - 1, &Size));
}

TEST_P(olGetProgramInfoTest, InvalidNullPointerPropValue) {
  size_t Size = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                sizeof(Size), nullptr));
}

// A `PropSize` larger than the size of the result is accepted.
TEST_P(olGetProgramInfoTest, SuccessLargerPropSize) {
  size_t Expected = 0;
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                  sizeof(Expected), &Expected));

  size_t Storage[4];
  std::fill(std::begin(Storage), std::end(Storage), size_t(0));
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                  sizeof(Storage), Storage));
  ASSERT_EQ(Storage[0], Expected);
}

// The size reported by `olGetProgramInfoSize` is accepted as `PropSize`.
TEST_P(olGetProgramInfoTest, SizeRoundTrip) {
  for (ol_program_info_t Prop :
       {OL_PROGRAM_INFO_IMAGE_BASE, OL_PROGRAM_INFO_IMAGE_SIZE}) {
    size_t PropSize = 0;
    ASSERT_SUCCESS(olGetProgramInfoSize(Program, Prop, &PropSize));
    ASSERT_GT(PropSize, 0u);
    std::vector<char> Storage(PropSize);
    ASSERT_SUCCESS(
        olGetProgramInfo(Program, Prop, Storage.size(), Storage.data()));
  }
}

// The image pointer and size do not change while the program exists.
TEST_P(olGetProgramInfoTest, ImageStable) {
  const void *Base = nullptr;
  size_t Size = 0;
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_BASE,
                                  sizeof(Base), &Base));
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                  sizeof(Size), &Size));

  ol_program_handle_t Other = nullptr;
  ASSERT_SUCCESS(olCreateProgram(Context, Device, DeviceBin->getBufferStart(),
                                 DeviceBin->getBufferSize(), &Other));

  const void *BaseAgain = nullptr;
  size_t SizeAgain = 0;
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_BASE,
                                  sizeof(BaseAgain), &BaseAgain));
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                  sizeof(SizeAgain), &SizeAgain));
  ASSERT_EQ(Base, BaseAgain);
  ASSERT_EQ(Size, SizeAgain);

  ASSERT_SUCCESS(olDestroyProgram(Other));
}

// olGetProgramInfo is thread safe; concurrent queries return consistent
// values.
TEST_P(olGetProgramInfoTest, ConcurrentQueries) {
  const void *Base = nullptr;
  size_t Size = 0;
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_BASE,
                                  sizeof(Base), &Base));
  ASSERT_SUCCESS(olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                  sizeof(Size), &Size));

  constexpr size_t NumThreads = 4;
  struct Result {
    ol_result_t BaseRes = nullptr;
    ol_result_t SizeRes = nullptr;
    const void *RetrievedBase = nullptr;
    size_t RetrievedSize = 0;
  };
  std::vector<Result> Results(NumThreads);
  std::vector<std::thread> Threads;
  for (size_t I = 0; I < NumThreads; ++I)
    Threads.emplace_back([&, I] {
      Result &R = Results[I];
      for (int Iter = 0; Iter < 100; ++Iter) {
        R.BaseRes = olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_BASE,
                                     sizeof(R.RetrievedBase), &R.RetrievedBase);
        if (R.BaseRes)
          return;
        R.SizeRes = olGetProgramInfo(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                     sizeof(R.RetrievedSize), &R.RetrievedSize);
        if (R.SizeRes)
          return;
      }
    });
  for (std::thread &T : Threads)
    T.join();

  for (const Result &R : Results) {
    ASSERT_SUCCESS(R.BaseRes);
    ASSERT_SUCCESS(R.SizeRes);
    ASSERT_EQ(R.RetrievedBase, Base);
    ASSERT_EQ(R.RetrievedSize, Size);
  }
}
