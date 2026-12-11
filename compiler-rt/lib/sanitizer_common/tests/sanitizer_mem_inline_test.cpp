//===-- sanitizer_mem_inline_test.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for sanitizer_mem_inline.h.
//===----------------------------------------------------------------------===//

#include "sanitizer_common/sanitizer_mem_inline.h"

#include <string.h>

#include <type_traits>

#include "gtest/gtest.h"

namespace __sanitizer {

template <typename SizeType>
class MemInlineTest : public ::testing::Test {};

using MemInlineTestSizes = ::testing::Types<
    std::integral_constant<uptr, 0>, std::integral_constant<uptr, 1>,
    std::integral_constant<uptr, 7>, std::integral_constant<uptr, 8>,
    std::integral_constant<uptr, 16>, std::integral_constant<uptr, 32>,
    std::integral_constant<uptr, 64>, std::integral_constant<uptr, 128>>;

TYPED_TEST_SUITE(MemInlineTest, MemInlineTestSizes, );

TYPED_TEST(MemInlineTest, CopyBytesInline) {
  constexpr uptr kBytes = TypeParam::value;
  constexpr uptr kPad = 16;
  alignas(16) u8 src_buf[kBytes + 2 * kPad];
  alignas(16) u8 dst_buf[kBytes + 2 * kPad];
  for (uptr i = 0; i < sizeof(src_buf); ++i)
    src_buf[i] = static_cast<u8>((i * 37 + 11) & 0xff);

  // Aligned u64* -> u64*.
  memset(dst_buf, 0xaa, sizeof(dst_buf));
  u64* dst64 = reinterpret_cast<u64*>(dst_buf + kPad);
  const u64* src64 = reinterpret_cast<const u64*>(src_buf + kPad);
  CopyBytesInline<kBytes>(dst64, src64);
  EXPECT_EQ(memcmp(dst_buf + kPad, src_buf + kPad, kBytes), 0);
  for (uptr i = 0; i < kPad; ++i) {
    EXPECT_EQ(dst_buf[i], 0xaa);
    EXPECT_EQ(dst_buf[kPad + kBytes + i], 0xaa);
  }

  // Aligned u64* dst, unaligned u8* src (offsets 1..7).
  for (uptr off = 1; off < 8; ++off) {
    memset(dst_buf, 0xbb, sizeof(dst_buf));
    const u8* src_unaligned = src_buf + off;
    CopyBytesInline<kBytes>(dst64, src_unaligned);
    EXPECT_EQ(memcmp(dst_buf + kPad, src_unaligned, kBytes), 0);
    for (uptr i = 0; i < kPad; ++i) {
      EXPECT_EQ(dst_buf[i], 0xbb);
      EXPECT_EQ(dst_buf[kPad + kBytes + i], 0xbb);
    }
  }

  // Unaligned u8* dst and src.
  memset(dst_buf, 0xcc, sizeof(dst_buf));
  u8* dst_unaligned = dst_buf + kPad + 3;
  const u8* src_unaligned = src_buf + kPad + 5;
  CopyBytesInline<kBytes>(dst_unaligned, src_unaligned);
  EXPECT_EQ(memcmp(dst_unaligned, src_unaligned, kBytes), 0);
  for (uptr i = 0; i < kPad + 3; ++i) EXPECT_EQ(dst_buf[i], 0xcc);
  for (uptr i = kPad + 3 + kBytes; i < sizeof(dst_buf); ++i)
    EXPECT_EQ(dst_buf[i], 0xcc);
}

TYPED_TEST(MemInlineTest, FillBytesInline) {
  constexpr uptr kBytes = TypeParam::value;
  constexpr uptr kPad = 16;
  alignas(16) u8 buf[kBytes + 2 * kPad];
  const u8 kValues[] = {0x00, 0xf3, 0xf5, 0xff};

  for (u8 val : kValues) {
    const u8 kCanary = static_cast<u8>(val ^ 0x5a);
    // Aligned u64*.
    memset(buf, kCanary, sizeof(buf));
    u64* dst64 = reinterpret_cast<u64*>(buf + kPad);
    FillBytesInline<kBytes>(dst64, val);
    for (uptr i = 0; i < kBytes; ++i) EXPECT_EQ(buf[kPad + i], val);
    for (uptr i = 0; i < kPad; ++i) {
      EXPECT_EQ(buf[i], kCanary);
      EXPECT_EQ(buf[kPad + kBytes + i], kCanary);
    }

    // Unaligned u8* (offsets 1..7).
    for (uptr off = 1; off < 8; ++off) {
      memset(buf, kCanary, sizeof(buf));
      u8* dst_u8 = buf + kPad + off;
      FillBytesInline<kBytes>(dst_u8, val);
      for (uptr i = 0; i < kBytes; ++i) EXPECT_EQ(dst_u8[i], val);
      for (uptr i = 0; i < kPad + off; ++i) EXPECT_EQ(buf[i], kCanary);
      for (uptr i = kPad + off + kBytes; i < sizeof(buf); ++i)
        EXPECT_EQ(buf[i], kCanary);
    }
  }
}

}  // namespace __sanitizer
