//===------- Offload API tests - olGetSymbolInfoSize ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <OffloadAPI.h>

#include "../common/Properties.hpp"

#include <cstring>
#include <thread>
#include <vector>

using olGetSymbolInfoSizeKernelTest = OffloadKernelTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olGetSymbolInfoSizeKernelTest);

OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE_WITH_PARAM(
    olGetSymbolInfoSizeGlobalTest, SymbolGlobalProperties,
    defaultPropertyTestPrinter<ol_symbol_info_t>);

TEST_P(olGetSymbolInfoSizeKernelTest, SuccessPropertySize) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetSymbolInfoSize(Kernel, OL_SYMBOL_INFO_KIND, &Size));
  ASSERT_EQ(Size, sizeof(ol_symbol_kind_t));
}

TEST_P(olGetSymbolInfoSizeGlobalTest, SuccessPropertySize) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetSymbolInfoSize(Global, Property, &Size));
  ASSERT_EQ(Size, PropertySize);
}

TEST_P(olGetSymbolInfoSizeKernelTest, InvalidNullHandle) {
  size_t Size = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olGetSymbolInfoSize(nullptr, OL_SYMBOL_INFO_KIND, &Size));
}

TEST_P(olGetSymbolInfoSizeKernelTest, InvalidSymbolInfoEnumeration) {
  size_t Size = 0;
  ASSERT_ERROR(OL_ERRC_INVALID_ENUMERATION,
               olGetSymbolInfoSize(Kernel, OL_SYMBOL_INFO_FORCE_UINT32, &Size));
}

TEST_P(olGetSymbolInfoSizeKernelTest, InvalidNullPointer) {
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olGetSymbolInfoSize(Kernel, OL_SYMBOL_INFO_KIND, nullptr));
}

// The size of each kernel property is the size of its type.
TEST_P(olGetSymbolInfoSizeKernelTest, SuccessStaticBlockMemSize) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetSymbolInfoSize(
      Kernel, OL_SYMBOL_INFO_KERNEL_STATIC_BLOCK_MEM_SIZE, &Size));
  ASSERT_EQ(Size, sizeof(uint32_t));
}

TEST_P(olGetSymbolInfoSizeKernelTest, SuccessMaxThreads) {
  size_t Size = 0;
  ASSERT_SUCCESS(
      olGetSymbolInfoSize(Kernel, OL_SYMBOL_INFO_KERNEL_MAX_THREADS, &Size));
  ASSERT_EQ(Size, sizeof(uint32_t));
}

// The size of NAME is the length of the name plus the terminating null.
TEST_P(olGetSymbolInfoSizeKernelTest, SuccessNameSize) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetSymbolInfoSize(Kernel, OL_SYMBOL_INFO_NAME, &Size));
  ASSERT_EQ(Size, strlen("foo") + 1);
}

TEST_P(olGetSymbolInfoSizeGlobalTest, SuccessNameSize) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetSymbolInfoSize(Global, OL_SYMBOL_INFO_NAME, &Size));
  ASSERT_EQ(Size, strlen("global") + 1);
}

// `PropName` does not apply to the kind of `Symbol`.
TEST_P(olGetSymbolInfoSizeKernelTest, InvalidGlobalProperties) {
  size_t Size = 0;
  for (ol_symbol_info_t Prop : {OL_SYMBOL_INFO_GLOBAL_VARIABLE_ADDRESS,
                                OL_SYMBOL_INFO_GLOBAL_VARIABLE_HOST_ADDRESS,
                                OL_SYMBOL_INFO_GLOBAL_VARIABLE_SIZE}) {
    SCOPED_TRACE(Prop);
    ASSERT_ERROR(OL_ERRC_SYMBOL_KIND, olGetSymbolInfoSize(Kernel, Prop, &Size));
  }
}

TEST_P(olGetSymbolInfoSizeGlobalTest, InvalidKernelProperties) {
  size_t Size = 0;
  for (ol_symbol_info_t Prop : {OL_SYMBOL_INFO_KERNEL_STATIC_BLOCK_MEM_SIZE,
                                OL_SYMBOL_INFO_KERNEL_MAX_THREADS}) {
    SCOPED_TRACE(Prop);
    ASSERT_ERROR(OL_ERRC_SYMBOL_KIND, olGetSymbolInfoSize(Global, Prop, &Size));
  }
}

// olGetSymbolInfoSize is thread safe; concurrent queries return consistent
// values.
TEST_P(olGetSymbolInfoSizeKernelTest, ConcurrentQueries) {
  constexpr size_t NumThreads = 4;
  struct Result {
    ol_result_t KindRes = nullptr;
    ol_result_t NameRes = nullptr;
    size_t KindSize = 0;
    size_t NameSize = 0;
  };
  std::vector<Result> Results(NumThreads);
  std::vector<std::thread> Threads;
  for (size_t I = 0; I < NumThreads; ++I)
    Threads.emplace_back([&, I] {
      Result &R = Results[I];
      for (int Iter = 0; Iter < 100; ++Iter) {
        R.KindRes =
            olGetSymbolInfoSize(Kernel, OL_SYMBOL_INFO_KIND, &R.KindSize);
        if (R.KindRes)
          return;
        R.NameRes =
            olGetSymbolInfoSize(Kernel, OL_SYMBOL_INFO_NAME, &R.NameSize);
        if (R.NameRes)
          return;
      }
    });
  for (std::thread &T : Threads)
    T.join();

  for (const Result &R : Results) {
    ASSERT_SUCCESS(R.KindRes);
    ASSERT_SUCCESS(R.NameRes);
    ASSERT_EQ(R.KindSize, sizeof(ol_symbol_kind_t));
    ASSERT_EQ(R.NameSize, strlen("foo") + 1);
  }
}
