//===- MemAllocTest.cpp - MemAlloc unit tests -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/MemAlloc.h"
#include "gtest/gtest.h"
#include <cstdlib>
#include <limits>

using namespace llvm;

namespace {

TEST(MemAllocTest, SafeMallocArray) {
  void *Ptr = safe_malloc_array(4, sizeof(int));
  ASSERT_NE(Ptr, nullptr);
  std::free(Ptr);

  // A zero count still returns a usable non-null pointer, matching
  // safe_malloc(0).
  Ptr = safe_malloc_array(0, sizeof(int));
  ASSERT_NE(Ptr, nullptr);
  std::free(Ptr);
}

TEST(MemAllocTest, SafeReallocArray) {
  void *Ptr = safe_malloc_array(2, sizeof(int));
  Ptr = safe_realloc_array(Ptr, 8, sizeof(int));
  ASSERT_NE(Ptr, nullptr);
  std::free(Ptr);
}

TEST(MemAllocTest, SafeMallocArrayOverflow) {
  const size_t Max = std::numeric_limits<size_t>::max();
  EXPECT_DEATH(safe_malloc_array(Max / 2 + 1, 2), "Allocation size overflow");
  EXPECT_DEATH(safe_malloc_array(Max, sizeof(void *)),
               "Allocation size overflow");
}

TEST(MemAllocTest, SafeReallocArrayOverflow) {
  const size_t Max = std::numeric_limits<size_t>::max();
  void *Ptr = safe_malloc_array(1, sizeof(int));
  EXPECT_DEATH(safe_realloc_array(Ptr, Max / 2 + 1, 2),
               "Allocation size overflow");
  std::free(Ptr);
}

} // namespace
