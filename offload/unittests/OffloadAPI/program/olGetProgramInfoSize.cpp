//===------- Offload API tests - olGetProgramInfoSize ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../common/Fixtures.hpp"
#include <OffloadAPI.h>
#include <gtest/gtest.h>
#include <thread>
#include <vector>

using olGetProgramInfoSizeTest = OffloadProgramTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olGetProgramInfoSizeTest);

TEST_P(olGetProgramInfoSizeTest, SuccessImageBase) {
  size_t Size = 0;
  ASSERT_SUCCESS(
      olGetProgramInfoSize(Program, OL_PROGRAM_INFO_IMAGE_BASE, &Size));
  ASSERT_EQ(Size, sizeof(void *));
}

TEST_P(olGetProgramInfoSizeTest, SuccessImageSize) {
  size_t Size = 0;
  ASSERT_SUCCESS(
      olGetProgramInfoSize(Program, OL_PROGRAM_INFO_IMAGE_SIZE, &Size));
  ASSERT_EQ(Size, sizeof(size_t));
}

TEST_P(olGetProgramInfoSizeTest, InvalidNullHandle) {
  size_t Size = 0;
  ASSERT_ERROR(
      OL_ERRC_INVALID_NULL_HANDLE,
      olGetProgramInfoSize(nullptr, OL_PROGRAM_INFO_IMAGE_SIZE, &Size));
}

TEST_P(olGetProgramInfoSizeTest, InvalidProgramInfoEnumeration) {
  size_t Size = 0;
  ASSERT_ERROR(
      OL_ERRC_INVALID_ENUMERATION,
      olGetProgramInfoSize(Program, OL_PROGRAM_INFO_FORCE_UINT32, &Size));
}

TEST_P(olGetProgramInfoSizeTest, InvalidNullPointer) {
  ASSERT_ERROR(
      OL_ERRC_INVALID_NULL_POINTER,
      olGetProgramInfoSize(Program, OL_PROGRAM_INFO_IMAGE_SIZE, nullptr));
}

// olGetProgramInfoSize is thread safe; concurrent queries return consistent
// values.
TEST_P(olGetProgramInfoSizeTest, ConcurrentQueries) {
  constexpr size_t NumThreads = 4;
  struct Result {
    ol_result_t BaseRes = nullptr;
    ol_result_t SizeRes = nullptr;
    size_t BaseSize = 0;
    size_t ImageSize = 0;
  };
  std::vector<Result> Results(NumThreads);
  std::vector<std::thread> Threads;
  for (size_t I = 0; I < NumThreads; ++I)
    Threads.emplace_back([&, I] {
      Result &R = Results[I];
      for (int Iter = 0; Iter < 100; ++Iter) {
        R.BaseRes = olGetProgramInfoSize(Program, OL_PROGRAM_INFO_IMAGE_BASE,
                                         &R.BaseSize);
        if (R.BaseRes)
          return;
        R.SizeRes = olGetProgramInfoSize(Program, OL_PROGRAM_INFO_IMAGE_SIZE,
                                         &R.ImageSize);
        if (R.SizeRes)
          return;
      }
    });
  for (std::thread &T : Threads)
    T.join();

  for (const Result &R : Results) {
    ASSERT_SUCCESS(R.BaseRes);
    ASSERT_SUCCESS(R.SizeRes);
    ASSERT_EQ(R.BaseSize, sizeof(void *));
    ASSERT_EQ(R.ImageSize, sizeof(size_t));
  }
}
