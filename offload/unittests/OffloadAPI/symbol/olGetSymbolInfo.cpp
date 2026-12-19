//===------- Offload API tests - olGetSymbolInfo --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <OffloadAPI.h>

#include "../common/Fixtures.hpp"

#include <cstring>
#include <thread>
#include <vector>

using olGetSymbolInfoKernelTest = OffloadKernelTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olGetSymbolInfoKernelTest);

using olGetSymbolInfoGlobalTest = OffloadGlobalTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olGetSymbolInfoGlobalTest);

// Size in bytes of `uint32_t global[64]`, as defined by the test program in
// device_code/global.cpp.
static constexpr size_t GlobalSize = 64 * sizeof(uint32_t);

TEST_P(olGetSymbolInfoKernelTest, SuccessKind) {
  ol_symbol_kind_t RetrievedKind;
  ASSERT_SUCCESS(olGetSymbolInfo(Kernel, OL_SYMBOL_INFO_KIND,
                                 sizeof(RetrievedKind), &RetrievedKind));
  ASSERT_EQ(RetrievedKind, OL_SYMBOL_KIND_KERNEL);
}

TEST_P(olGetSymbolInfoGlobalTest, SuccessKind) {
  ol_symbol_kind_t RetrievedKind;
  ASSERT_SUCCESS(olGetSymbolInfo(Global, OL_SYMBOL_INFO_KIND,
                                 sizeof(RetrievedKind), &RetrievedKind));
  ASSERT_EQ(RetrievedKind, OL_SYMBOL_KIND_GLOBAL_VARIABLE);
}

TEST_P(olGetSymbolInfoKernelTest, SuccessName) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetSymbolInfoSize(Kernel, OL_SYMBOL_INFO_NAME, &Size));
  std::vector<char> Name(Size);
  ASSERT_SUCCESS(
      olGetSymbolInfo(Kernel, OL_SYMBOL_INFO_NAME, Size, Name.data()));
  ASSERT_STREQ(Name.data(), "foo");
}

TEST_P(olGetSymbolInfoGlobalTest, SuccessName) {
  size_t Size = 0;
  ASSERT_SUCCESS(olGetSymbolInfoSize(Global, OL_SYMBOL_INFO_NAME, &Size));
  std::vector<char> Name(Size);
  ASSERT_SUCCESS(
      olGetSymbolInfo(Global, OL_SYMBOL_INFO_NAME, Size, Name.data()));
  ASSERT_STREQ(Name.data(), "global");
}

TEST_P(olGetSymbolInfoKernelTest, InvalidAddress) {
  void *RetrievedAddr;
  ASSERT_ERROR(OL_ERRC_SYMBOL_KIND,
               olGetSymbolInfo(Kernel, OL_SYMBOL_INFO_GLOBAL_VARIABLE_ADDRESS,
                               sizeof(RetrievedAddr), &RetrievedAddr));
}

TEST_P(olGetSymbolInfoGlobalTest, SuccessAddress) {
  void *RetrievedAddr = nullptr;
  ASSERT_SUCCESS(olGetSymbolInfo(Global, OL_SYMBOL_INFO_GLOBAL_VARIABLE_ADDRESS,
                                 sizeof(RetrievedAddr), &RetrievedAddr));
  ASSERT_NE(RetrievedAddr, nullptr);
}

using olGetSymbolInfoImageVariableTest = OffloadImageVariableTest;
OFFLOAD_TESTS_INSTANTIATE_DEVICE_FIXTURE(olGetSymbolInfoImageVariableTest);

TEST_P(olGetSymbolInfoImageVariableTest, SuccessKind) {
  ol_symbol_kind_t RetrievedKind;
  ASSERT_SUCCESS(olGetSymbolInfo(Image, OL_SYMBOL_INFO_KIND,
                                 sizeof(RetrievedKind), &RetrievedKind));
  ASSERT_EQ(RetrievedKind, OL_SYMBOL_KIND_GLOBAL_VARIABLE);
}

TEST_P(olGetSymbolInfoImageVariableTest, SuccessSize) {
  size_t RetrievedSize = 0;
  ASSERT_SUCCESS(olGetSymbolInfo(Image, OL_SYMBOL_INFO_GLOBAL_VARIABLE_SIZE,
                                 sizeof(RetrievedSize), &RetrievedSize));
  ASSERT_EQ(RetrievedSize, 4 * sizeof(uint32_t));
}

TEST_P(olGetSymbolInfoImageVariableTest, SuccessAddressContents) {
  const void *RetrievedAddr = nullptr;
  ASSERT_SUCCESS(olGetSymbolInfo(Image,
                                 OL_SYMBOL_INFO_GLOBAL_VARIABLE_HOST_ADDRESS,
                                 sizeof(RetrievedAddr), &RetrievedAddr));
  ASSERT_NE(RetrievedAddr, nullptr);
  const uint32_t *Data = static_cast<const uint32_t *>(RetrievedAddr);
  for (uint32_t I = 0; I < 4; I++)
    ASSERT_EQ(Data[I], I + 1);
}

TEST_P(olGetSymbolInfoKernelTest, InvalidSize) {
  size_t RetrievedSize;
  ASSERT_ERROR(OL_ERRC_SYMBOL_KIND,
               olGetSymbolInfo(Kernel, OL_SYMBOL_INFO_GLOBAL_VARIABLE_SIZE,
                               sizeof(RetrievedSize), &RetrievedSize));
}

TEST_P(olGetSymbolInfoGlobalTest, SuccessSize) {
  size_t RetrievedSize = 0;
  ASSERT_SUCCESS(olGetSymbolInfo(Global, OL_SYMBOL_INFO_GLOBAL_VARIABLE_SIZE,
                                 sizeof(RetrievedSize), &RetrievedSize));
  ASSERT_EQ(RetrievedSize, GlobalSize);
}

TEST_P(olGetSymbolInfoKernelTest, InvalidNullHandle) {
  ol_symbol_kind_t RetrievedKind;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_HANDLE,
               olGetSymbolInfo(nullptr, OL_SYMBOL_INFO_KIND,
                               sizeof(RetrievedKind), &RetrievedKind));
}

TEST_P(olGetSymbolInfoKernelTest, InvalidSymbolInfoEnumeration) {
  ol_symbol_kind_t RetrievedKind;
  ASSERT_ERROR(OL_ERRC_INVALID_ENUMERATION,
               olGetSymbolInfo(Kernel, OL_SYMBOL_INFO_FORCE_UINT32,
                               sizeof(RetrievedKind), &RetrievedKind));
}

TEST_P(olGetSymbolInfoKernelTest, InvalidSizeZero) {
  ol_symbol_kind_t RetrievedKind;
  ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
               olGetSymbolInfo(Kernel, OL_SYMBOL_INFO_KIND, 0, &RetrievedKind));
}

TEST_P(olGetSymbolInfoKernelTest, InvalidSizeSmall) {
  ol_symbol_kind_t RetrievedKind;
  ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
               olGetSymbolInfo(Kernel, OL_SYMBOL_INFO_KIND,
                               sizeof(RetrievedKind) - 1, &RetrievedKind));
}

TEST_P(olGetSymbolInfoKernelTest, InvalidNullPointerPropValue) {
  ol_symbol_kind_t RetrievedKind;
  ASSERT_ERROR(OL_ERRC_INVALID_NULL_POINTER,
               olGetSymbolInfo(Kernel, OL_SYMBOL_INFO_KIND,
                               sizeof(RetrievedKind), nullptr));
}

TEST_P(olGetSymbolInfoKernelTest, SuccessStaticBlockMemSize) {
  // Any value is legitimate; the sentinel is unlikely to be a real size.
  constexpr uint32_t Sentinel = 0xA5A5A5A5u;
  uint32_t Size = Sentinel;
  ASSERT_SUCCESS(olGetSymbolInfo(Kernel,
                                 OL_SYMBOL_INFO_KERNEL_STATIC_BLOCK_MEM_SIZE,
                                 sizeof(Size), &Size));
  ASSERT_NE(Size, Sentinel);
}

TEST_P(olGetSymbolInfoKernelTest, SuccessMaxThreads) {
  // Any value is legitimate; the sentinel is unlikely to be a real limit.
  constexpr uint32_t Sentinel = 0xA5A5A5A5u;
  uint32_t Threads = Sentinel;
  ASSERT_SUCCESS(olGetSymbolInfo(Kernel, OL_SYMBOL_INFO_KERNEL_MAX_THREADS,
                                 sizeof(Threads), &Threads));
  ASSERT_NE(Threads, Sentinel);
}

// `PropName` does not apply to the kind of `Symbol`.
TEST_P(olGetSymbolInfoGlobalTest, InvalidStaticBlockMemSize) {
  uint32_t Size = 0;
  ASSERT_ERROR(OL_ERRC_SYMBOL_KIND,
               olGetSymbolInfo(Global,
                               OL_SYMBOL_INFO_KERNEL_STATIC_BLOCK_MEM_SIZE,
                               sizeof(Size), &Size));
}

TEST_P(olGetSymbolInfoGlobalTest, InvalidMaxThreads) {
  uint32_t Threads = 0;
  ASSERT_ERROR(OL_ERRC_SYMBOL_KIND,
               olGetSymbolInfo(Global, OL_SYMBOL_INFO_KERNEL_MAX_THREADS,
                               sizeof(Threads), &Threads));
}

TEST_P(olGetSymbolInfoKernelTest, InvalidHostAddressForKernel) {
  const void *Addr = nullptr;
  ASSERT_ERROR(OL_ERRC_SYMBOL_KIND,
               olGetSymbolInfo(Kernel,
                               OL_SYMBOL_INFO_GLOBAL_VARIABLE_HOST_ADDRESS,
                               sizeof(Addr), &Addr));
}

// The size reported by olGetSymbolInfoSize and any larger size are accepted by
// olGetSymbolInfo and one byte less is rejected, for every property of the
// kind.
TEST_P(olGetSymbolInfoKernelTest, SizeRoundTrip) {
  for (ol_symbol_info_t Prop : {OL_SYMBOL_INFO_KIND, OL_SYMBOL_INFO_NAME,
                                OL_SYMBOL_INFO_KERNEL_STATIC_BLOCK_MEM_SIZE,
                                OL_SYMBOL_INFO_KERNEL_MAX_THREADS}) {
    SCOPED_TRACE(Prop);
    size_t Size = 0;
    ASSERT_SUCCESS(olGetSymbolInfoSize(Kernel, Prop, &Size));
    ASSERT_GT(Size, 1u);

    std::vector<char> Buffer(Size + 1);
    ASSERT_SUCCESS(olGetSymbolInfo(Kernel, Prop, Size, Buffer.data()));
    ASSERT_SUCCESS(olGetSymbolInfo(Kernel, Prop, Size + 1, Buffer.data()));
    ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
                 olGetSymbolInfo(Kernel, Prop, Size - 1, Buffer.data()));
  }
}

TEST_P(olGetSymbolInfoGlobalTest, SizeRoundTrip) {
  for (ol_symbol_info_t Prop : {OL_SYMBOL_INFO_KIND, OL_SYMBOL_INFO_NAME,
                                OL_SYMBOL_INFO_GLOBAL_VARIABLE_ADDRESS,
                                OL_SYMBOL_INFO_GLOBAL_VARIABLE_HOST_ADDRESS,
                                OL_SYMBOL_INFO_GLOBAL_VARIABLE_SIZE}) {
    SCOPED_TRACE(Prop);
    size_t Size = 0;
    ASSERT_SUCCESS(olGetSymbolInfoSize(Global, Prop, &Size));
    ASSERT_GT(Size, 1u);

    std::vector<char> Buffer(Size + 1);
    ASSERT_SUCCESS(olGetSymbolInfo(Global, Prop, Size, Buffer.data()));
    ASSERT_SUCCESS(olGetSymbolInfo(Global, Prop, Size + 1, Buffer.data()));
    ASSERT_ERROR(OL_ERRC_INVALID_SIZE,
                 olGetSymbolInfo(Global, Prop, Size - 1, Buffer.data()));
  }
}

// A larger `PropSize` is accepted. The value is written and the remaining
// storage is left untouched.
TEST_P(olGetSymbolInfoGlobalTest, SuccessLargerPropSize) {
  constexpr uint64_t Sentinel = 0xA5A5A5A5A5A5A5A5ull;
  uint64_t Buffer[2] = {0, Sentinel};
  ASSERT_SUCCESS(olGetSymbolInfo(Global, OL_SYMBOL_INFO_GLOBAL_VARIABLE_SIZE,
                                 sizeof(Buffer), Buffer));
  size_t Written;
  std::memcpy(&Written, Buffer, sizeof(Written));
  ASSERT_EQ(Written, GlobalSize);
  ASSERT_EQ(Buffer[1], Sentinel);
}

// olGetSymbolInfo is thread safe; concurrent queries return consistent values.
TEST_P(olGetSymbolInfoGlobalTest, ConcurrentQueries) {
  constexpr size_t NumThreads = 4;
  struct Result {
    ol_result_t KindRes = nullptr;
    ol_result_t SizeRes = nullptr;
    ol_symbol_kind_t Kind = OL_SYMBOL_KIND_KERNEL;
    size_t Size = 0;
  };
  std::vector<Result> Results(NumThreads);
  std::vector<std::thread> Threads;
  for (size_t I = 0; I < NumThreads; ++I)
    Threads.emplace_back([&, I] {
      Result &R = Results[I];
      for (int Iter = 0; Iter < 100; ++Iter) {
        R.KindRes = olGetSymbolInfo(Global, OL_SYMBOL_INFO_KIND, sizeof(R.Kind),
                                    &R.Kind);
        if (R.KindRes)
          return;
        R.SizeRes = olGetSymbolInfo(Global, OL_SYMBOL_INFO_GLOBAL_VARIABLE_SIZE,
                                    sizeof(R.Size), &R.Size);
        if (R.SizeRes)
          return;
      }
    });
  for (std::thread &T : Threads)
    T.join();

  for (const Result &R : Results) {
    ASSERT_SUCCESS(R.KindRes);
    ASSERT_SUCCESS(R.SizeRes);
    ASSERT_EQ(R.Kind, OL_SYMBOL_KIND_GLOBAL_VARIABLE);
    ASSERT_EQ(R.Size, GlobalSize);
  }
}
