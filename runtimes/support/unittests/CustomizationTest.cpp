//===- CustomizationTest.cpp - Tests for the rts customization points ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TestUtils.h"
#include "llvm-rts/ADT/SmallVector.h"
#include "llvm-rts/ADT/StringRef.h"
#include "gtest/gtest.h"
#include <cstring>

namespace {

int num_failed_checks, num_memcpy, num_memcmp, num_strlen;

struct CountingOps : UncheckedTestOps {
  static constexpr bool checksEnabled = true;
  static void check(bool cond, const char *) {
    if (!cond)
      ++num_failed_checks;
  }
  static void *memCpy(void *dst, const void *src, size_t num) {
    ++num_memcpy;
    return memcpy(dst, src, num);
  }
  static int memCmp(const void *lhs, const void *rhs, size_t num) {
    ++num_memcmp;
    return memcmp(lhs, rhs, num);
  }
  static size_t strLen(const char *str) {
    ++num_strlen;
    return strlen(str);
  }
};

using CountingStringRef = llvm_rts::StringRef<CountingOps>;

TEST(CustomizationTest, Check) {
  num_failed_checks = 0;
  CountingStringRef s(nullptr, 1);
  EXPECT_EQ(num_failed_checks, 1);
}

TEST(CustomizationTest, DisabledCheck) {
  llvm_rts::StringRef<UncheckedTestOps> s(nullptr, 1);
  EXPECT_EQ(s.size(), 1u);

  int data[] = {1, 2};
  llvm_rts::SmallVector<int, 2, UncheckedTestOps> v(data, 2);
  EXPECT_EQ(v[1], 2);
}

TEST(CustomizationTest, MemCpy) {
  llvm_rts::SmallVector<int, 1, CountingOps> v;
  v.push_back(1);
  num_memcpy = 0;
  v.push_back(2); // moves the inline element to the heap
  EXPECT_EQ(num_memcpy, 1);
  EXPECT_EQ(v[0], 1);
  EXPECT_EQ(v[1], 2);
}

TEST(CustomizationTest, StrLenAndMemCmp) {
  num_strlen = 0;
  CountingStringRef s("abc");
  CountingStringRef prefix("ab");
  EXPECT_EQ(num_strlen, 2);
  EXPECT_EQ(s.size(), 3u);

  num_memcmp = 0;
  EXPECT_TRUE(s.consume_front(prefix));
  EXPECT_EQ(num_memcmp, 1);
  EXPECT_EQ(s.size(), 1u);
}

} // namespace
