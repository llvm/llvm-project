//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for wcslcat.
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "hdr/types/wchar_t.h"
#include "src/wchar/wcslcat.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcWCSLCatTest, TooBig) {
  const wchar_t *src = L"cd";
  wchar_t dst[4]{L"ab"};
  size_t res = LIBC_NAMESPACE::wcslcat(dst, src, 3);
  ASSERT_TRUE(dst[0] == L'a');
  ASSERT_TRUE(dst[1] == L'b');
  ASSERT_TRUE(dst[2] == L'\0');
  // Should still return src length + dst length
  ASSERT_EQ(res, size_t(4));
  // Not enough space to copy d
  res = LIBC_NAMESPACE::wcslcat(dst, src, 4);
  ASSERT_TRUE(dst[0] == L'a');
  ASSERT_TRUE(dst[1] == L'b');
  ASSERT_TRUE(dst[2] == L'c');
  ASSERT_TRUE(dst[3] == L'\0');
  ASSERT_EQ(res, size_t(4));
}

TEST(LlvmLibcWCSLCatTest, Smaller) {
  const wchar_t *src = L"cd";
  wchar_t dst[7]{L"ab"};
  size_t res = LIBC_NAMESPACE::wcslcat(dst, src, 7);
  ASSERT_TRUE(dst[0] == L'a');
  ASSERT_TRUE(dst[1] == L'b');
  ASSERT_TRUE(dst[2] == L'c');
  ASSERT_TRUE(dst[3] == L'd');
  ASSERT_TRUE(dst[4] == L'\0');
  ASSERT_EQ(res, size_t(4));
}

TEST(LlvmLibcWCSLCatTest, SmallerNoOverwriteAfter0) {
  const wchar_t *src = L"cd";
  wchar_t dst[8]{L"ab\0\0efg"};
  size_t res = LIBC_NAMESPACE::wcslcat(dst, src, 8);
  ASSERT_TRUE(dst[0] == L'a');
  ASSERT_TRUE(dst[1] == L'b');
  ASSERT_TRUE(dst[2] == L'c');
  ASSERT_TRUE(dst[3] == L'd');
  ASSERT_TRUE(dst[4] == L'\0');
  ASSERT_TRUE(dst[5] == L'f');
  ASSERT_TRUE(dst[6] == L'g');
  ASSERT_TRUE(dst[7] == L'\0');
  ASSERT_EQ(res, size_t(4));
}

TEST(LlvmLibcWCSLCatTest, DstsizeLessThanDstlen) {
  const wchar_t *src = L"d";
  wchar_t dst[4]{L"abc"};
  // Should return src length + dst size
  size_t res = LIBC_NAMESPACE::wcslcat(dst, src, 2);
  ASSERT_TRUE(dst[0] == L'a');
  ASSERT_TRUE(dst[1] == L'b');
  ASSERT_TRUE(dst[2] == L'c');
  ASSERT_TRUE(dst[3] == L'\0');
  ASSERT_EQ(res, size_t(3));
}

TEST(LlvmLibcWCSLCatTest, LargeDstsize) {
  const wchar_t *src = L"bc";
  if constexpr (sizeof(size_t) >= 4) {
    wchar_t dst1[4]{L"a"};
    EXPECT_EQ(LIBC_NAMESPACE::wcslcat(dst1, src, (size_t{1} << 31) + 2),
              size_t(3));
    EXPECT_EQ(dst1[0], L'a');
    EXPECT_EQ(dst1[1], L'b');
    EXPECT_EQ(dst1[2], L'c');
    EXPECT_EQ(dst1[3], L'\0');
  }

  wchar_t dst2[4]{L"a"};
  EXPECT_EQ(LIBC_NAMESPACE::wcslcat(dst2, src, SIZE_MAX), size_t(3));
  EXPECT_EQ(dst2[0], L'a');
  EXPECT_EQ(dst2[1], L'b');
  EXPECT_EQ(dst2[2], L'c');
  EXPECT_EQ(dst2[3], L'\0');
}

TEST(LlvmLibcWCSLCatTest, UnterminatedDst) {
  struct BoundedDst {
    wchar_t dst[4];
    wchar_t tail[2];
  } buf = {{L'a', L'b', L'c', L'd'}, {L'x', L'\0'}};
  EXPECT_EQ(LIBC_NAMESPACE::wcslcat(buf.dst, L"ef", 4), size_t(6));
  EXPECT_EQ(buf.dst[0], L'a');
  EXPECT_EQ(buf.dst[1], L'b');
  EXPECT_EQ(buf.dst[2], L'c');
  EXPECT_EQ(buf.dst[3], L'd');
  EXPECT_EQ(buf.tail[0], L'x');
}

TEST(LlvmLibcWCSLCatTest, ZeroDstsize) {
  wchar_t dst[2] = {L'a', L'\0'};
  EXPECT_EQ(LIBC_NAMESPACE::wcslcat(dst, L"bc", 0), size_t(2));
  EXPECT_EQ(dst[0], L'a');
  EXPECT_EQ(dst[1], L'\0');
  EXPECT_EQ(LIBC_NAMESPACE::wcslcat(nullptr, L"abc", 0), size_t(3));
}
