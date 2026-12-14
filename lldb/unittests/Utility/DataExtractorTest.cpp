//===-- DataExtractorTest.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "gtest/gtest.h"

#include "lldb/Utility/DataExtractor.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/SmallString.h"

#include <cstdint>
#include <cstring>

using namespace lldb_private;

namespace {
/// Destination for the multi-value GetU16/GetU32/GetU64 overloads. The usable
/// region starts one byte into an 8-byte aligned object, so its address is
/// misaligned for every type extracted into it below.
struct alignas(8) UnalignedDest {
  uint8_t pad;
  uint8_t data[24];
};

/// Byte written over an UnalignedDest before each extraction, so that a write
/// past the values that were asked for is visible afterwards.
constexpr uint8_t g_fill = 0xAA;

/// Read element \a i of type \c T out of \a dest without forming a misaligned
/// pointer to \c T.
template <typename T> T GetElement(const UnalignedDest &dest, size_t i) {
  T value;
  memcpy(&value, dest.data + i * sizeof(T), sizeof(T));
  return value;
}

/// Offset of the first byte of \a dest at or after \a from that no longer holds
/// g_fill, or sizeof(UnalignedDest::data) if the fill is still intact. Lets a
/// test assert that an extraction wrote no further than it was asked to.
size_t FirstWrittenByte(const UnalignedDest &dest, size_t from) {
  for (size_t i = from; i < sizeof(dest.data); ++i)
    if (dest.data[i] != g_fill)
      return i;
  return sizeof(dest.data);
}

/// Source for the GetU16/GetU32/GetU64 array tests. Reads start at offset 1, so
/// they are misaligned for every type extracted, as is the UnalignedDest they
/// are copied into.
///
/// The expected values do not depend on the host byte order. A DataExtractor
/// converts from the data's byte order to the host's, so the little- and
/// big-endian cases together always exercise both the straight-copy and the
/// byte-swapping path, whichever way round the host is.
alignas(8) constexpr uint8_t g_buffer[] = {0x00, 0x01, 0x23, 0x45, 0x67, 0x89,
                                           0xab, 0xcd, 0xef, 0x11, 0x22, 0x33,
                                           0x44, 0x55, 0x66, 0x77, 0x88};
} // namespace

TEST(DataExtractorTest, GetBitfield) {
  uint8_t buffer[] = {0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF};
  DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig, sizeof(void *));

  lldb::offset_t offset;

  offset = 0;
  ASSERT_EQ(buffer[1], LE.GetMaxU64Bitfield(&offset, sizeof(buffer), 8, 8));
  offset = 0;
  ASSERT_EQ(buffer[1], BE.GetMaxU64Bitfield(&offset, sizeof(buffer), 8, 8));
  offset = 0;
  ASSERT_EQ(static_cast<uint64_t>(0xEFCDAB8967452301),
            LE.GetMaxU64Bitfield(&offset, sizeof(buffer), 64, 0));
  offset = 0;
  ASSERT_EQ(static_cast<uint64_t>(0x0123456789ABCDEF),
            BE.GetMaxU64Bitfield(&offset, sizeof(buffer), 64, 0));
  offset = 0;
  ASSERT_EQ(static_cast<uint64_t>(0x01234567),
            BE.GetMaxU64Bitfield(&offset, sizeof(buffer), 32, 0));
  offset = 0;
  ASSERT_EQ(static_cast<uint64_t>(0x012345678),
            BE.GetMaxU64Bitfield(&offset, sizeof(buffer), 36, 0));

  offset = 0;
  ASSERT_EQ(int8_t(buffer[1]),
            LE.GetMaxS64Bitfield(&offset, sizeof(buffer), 8, 8));
  offset = 0;
  ASSERT_EQ(int8_t(buffer[1]),
            BE.GetMaxS64Bitfield(&offset, sizeof(buffer), 8, 8));
  offset = 0;
  ASSERT_EQ(static_cast<int64_t>(0xEFCDAB8967452301),
            LE.GetMaxS64Bitfield(&offset, sizeof(buffer), 64, 0));
  offset = 0;
  ASSERT_EQ(static_cast<int64_t>(0x0123456789ABCDEF),
            BE.GetMaxS64Bitfield(&offset, sizeof(buffer), 64, 0));
}

TEST(DataExtractorTest, PeekData) {
  uint8_t buffer[] = {0x01, 0x02, 0x03, 0x04};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  EXPECT_EQ(buffer + 0, E.PeekData(0, 0));
  EXPECT_EQ(buffer + 0, E.PeekData(0, 4));
  EXPECT_EQ(nullptr, E.PeekData(0, 5));

  EXPECT_EQ(buffer + 2, E.PeekData(2, 0));
  EXPECT_EQ(buffer + 2, E.PeekData(2, 2));
  EXPECT_EQ(nullptr, E.PeekData(2, 3));

  EXPECT_EQ(buffer + 4, E.PeekData(4, 0));
  EXPECT_EQ(nullptr, E.PeekData(4, 1));
}

TEST(DataExtractorTest, GetCStr) {
  uint8_t buffer[] = {'X', 'f', 'o', 'o', '\0'};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  lldb::offset_t offset = 1;
  EXPECT_STREQ("foo", E.GetCStr(&offset));
  EXPECT_EQ(5U, offset);
}

TEST(DataExtractorTest, GetCStrEmpty) {
  uint8_t buffer[] = {'X', '\0'};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  lldb::offset_t offset = 1;
  EXPECT_STREQ("", E.GetCStr(&offset));
  EXPECT_EQ(2U, offset);
}

TEST(DataExtractorTest, GetCStrUnterminated) {
  uint8_t buffer[] = {'X', 'f', 'o', 'o'};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  lldb::offset_t offset = 1;
  EXPECT_EQ(nullptr, E.GetCStr(&offset));
  EXPECT_EQ(1U, offset);
}

TEST(DataExtractorTest, GetCStrAtEnd) {
  uint8_t buffer[] = {'X'};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  lldb::offset_t offset = 1;
  EXPECT_EQ(nullptr, E.GetCStr(&offset));
  EXPECT_EQ(1U, offset);
}

TEST(DataExtractorTest, PeekCStr) {
  uint8_t buffer[] = {'X', 'f', 'o', 'o', '\0'};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  EXPECT_EQ("foo", E.PeekCStr(1));
  EXPECT_EQ("", E.PeekCStr(4));
  EXPECT_EQ(std::nullopt, E.PeekCStr(5));

  // The result is null-terminated, so data() is a valid C string.
  EXPECT_STREQ("foo", E.PeekCStr(1)->data());
}

TEST(DataExtractorTest, PeekCStrUnterminated) {
  uint8_t buffer[] = {'X', 'f', 'o', 'o'};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  EXPECT_EQ(std::nullopt, E.PeekCStr(1));
}

TEST(DataExtractorTest, GetCStrAtNullOffset) {
  uint8_t buffer[] = {'f', 'o', 'o', '\0'};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  lldb::offset_t offset = 0;
  EXPECT_STREQ("foo", E.GetCStr(&offset));
  EXPECT_EQ(4U, offset);
}

TEST(DataExtractorTest, UncommonAddressSize) {
  uint8_t buffer[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};
  DataExtractor E2(buffer, sizeof buffer, lldb::eByteOrderLittle, 2);
  DataExtractor E5(buffer, sizeof buffer, lldb::eByteOrderLittle, 5);
  DataExtractor E7(buffer, sizeof buffer, lldb::eByteOrderLittle, 7);

  lldb::offset_t offset;

  // Test 2-byte addresses (for AVR).
  offset = 0;
  EXPECT_EQ(0x0201U, E2.GetMaxU64(&offset, 2));
  EXPECT_EQ(2U, offset);
  offset = 0;
  EXPECT_EQ(0x0201U, E2.GetAddress(&offset));
  EXPECT_EQ(2U, offset);

  // Test 5-byte addresses.
  offset = 0;
  EXPECT_EQ(0x030201U, E5.GetMaxU64(&offset, 3));
  EXPECT_EQ(3U, offset);
  offset = 3;
  EXPECT_EQ(0x0807060504U, E5.GetAddress(&offset));
  EXPECT_EQ(8U, offset);

  // Test 7-byte addresses.
  offset = 0;
  EXPECT_EQ(0x0504030201U, E7.GetMaxU64(&offset, 5));
  EXPECT_EQ(5U, offset);
  offset = 0;
  EXPECT_EQ(0x07060504030201U, E7.GetAddress(&offset));
  EXPECT_EQ(7U, offset);
}

TEST(DataExtractorTest, GetMaxU64) {
  uint8_t buffer[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};
  DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig, sizeof(void *));

  lldb::offset_t offset;

  // Check with the minimum allowed byte size.
  offset = 0;
  EXPECT_EQ(0x01U, LE.GetMaxU64(&offset, 1));
  EXPECT_EQ(1U, offset);
  offset = 0;
  EXPECT_EQ(0x01U, BE.GetMaxU64(&offset, 1));
  EXPECT_EQ(1U, offset);

  // Check with a non-zero offset.
  offset = 1;
  EXPECT_EQ(0x0302U, LE.GetMaxU64(&offset, 2));
  EXPECT_EQ(3U, offset);
  offset = 1;
  EXPECT_EQ(0x0203U, BE.GetMaxU64(&offset, 2));
  EXPECT_EQ(3U, offset);

  // Check with the byte size not being a multiple of 2.
  offset = 0;
  EXPECT_EQ(0x07060504030201U, LE.GetMaxU64(&offset, 7));
  EXPECT_EQ(7U, offset);
  offset = 0;
  EXPECT_EQ(0x01020304050607U, BE.GetMaxU64(&offset, 7));
  EXPECT_EQ(7U, offset);

  // Check with the maximum allowed byte size.
  offset = 0;
  EXPECT_EQ(0x0807060504030201U, LE.GetMaxU64(&offset, 8));
  EXPECT_EQ(8U, offset);
  offset = 0;
  EXPECT_EQ(0x0102030405060708U, BE.GetMaxU64(&offset, 8));
  EXPECT_EQ(8U, offset);
}

TEST(DataExtractorTest, GetMaxS64) {
  uint8_t buffer[] = {0x01, 0x02, 0x83, 0x04, 0x05, 0x06, 0x07, 0x08};
  DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig, sizeof(void *));

  lldb::offset_t offset;

  // Check with the minimum allowed byte size.
  offset = 0;
  EXPECT_EQ(0x01, LE.GetMaxS64(&offset, 1));
  EXPECT_EQ(1U, offset);
  offset = 0;
  EXPECT_EQ(0x01, BE.GetMaxS64(&offset, 1));
  EXPECT_EQ(1U, offset);

  // Check that sign extension works correctly.
  offset = 0;
  int64_t value = LE.GetMaxS64(&offset, 3);
  EXPECT_EQ(0xffffffffff830201U, *reinterpret_cast<uint64_t *>(&value));
  EXPECT_EQ(3U, offset);
  offset = 2;
  value = BE.GetMaxS64(&offset, 3);
  EXPECT_EQ(0xffffffffff830405U, *reinterpret_cast<uint64_t *>(&value));
  EXPECT_EQ(5U, offset);

  // Check with the maximum allowed byte size.
  offset = 0;
  EXPECT_EQ(0x0807060504830201, LE.GetMaxS64(&offset, 8));
  EXPECT_EQ(8U, offset);
  offset = 0;
  EXPECT_EQ(0x0102830405060708, BE.GetMaxS64(&offset, 8));
  EXPECT_EQ(8U, offset);
}

TEST(DataExtractorTest, GetMaxU64_unchecked) {
  uint8_t buffer[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};
  DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig, sizeof(void *));

  lldb::offset_t offset;

  // Check with the minimum allowed byte size.
  offset = 0;
  EXPECT_EQ(0x01U, LE.GetMaxU64_unchecked(&offset, 1));
  EXPECT_EQ(1U, offset);
  offset = 0;
  EXPECT_EQ(0x01U, BE.GetMaxU64_unchecked(&offset, 1));
  EXPECT_EQ(1U, offset);

  // Check with a non-zero offset.
  offset = 1;
  EXPECT_EQ(0x0302U, LE.GetMaxU64_unchecked(&offset, 2));
  EXPECT_EQ(3U, offset);
  offset = 1;
  EXPECT_EQ(0x0203U, BE.GetMaxU64_unchecked(&offset, 2));
  EXPECT_EQ(3U, offset);

  // Check with the byte size not being a multiple of 2.
  offset = 0;
  EXPECT_EQ(0x07060504030201U, LE.GetMaxU64_unchecked(&offset, 7));
  EXPECT_EQ(7U, offset);
  offset = 0;
  EXPECT_EQ(0x01020304050607U, BE.GetMaxU64_unchecked(&offset, 7));
  EXPECT_EQ(7U, offset);

  // Check with the maximum allowed byte size.
  offset = 0;
  EXPECT_EQ(0x0807060504030201U, LE.GetMaxU64_unchecked(&offset, 8));
  EXPECT_EQ(8U, offset);
  offset = 0;
  EXPECT_EQ(0x0102030405060708U, BE.GetMaxU64_unchecked(&offset, 8));
  EXPECT_EQ(8U, offset);
}

TEST(DataExtractorTest, GetSLEB128_bit63) {
  uint8_t buffer[] = {0xff, 0x80, 0xff, 0x80, 0xff, 0x80, 0xff, 0x80, 0x7f};

  DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig, sizeof(void *));

  lldb::offset_t offset;

  int64_t expected =
      0b1111111100000001111111000000011111110000000111111100000001111111;
  offset = 0;
  EXPECT_EQ(expected, LE.GetSLEB128(&offset));
  EXPECT_EQ(9U, offset);
  offset = 0;
  EXPECT_EQ(expected, BE.GetSLEB128(&offset));
  EXPECT_EQ(9U, offset);
}

TEST(DataExtractorTest, GetULEB128_bit63) {
  uint8_t buffer[] = {0xff, 0x80, 0xff, 0x80, 0xff, 0x80, 0xff, 0x80, 0x7f};

  DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig, sizeof(void *));

  lldb::offset_t offset;

  uint64_t expected =
      0b0111111100000001111111000000011111110000000111111100000001111111;
  offset = 0;
  EXPECT_EQ(expected, LE.GetULEB128(&offset));
  EXPECT_EQ(9U, offset);
  offset = 0;
  EXPECT_EQ(expected, BE.GetULEB128(&offset));
  EXPECT_EQ(9U, offset);
}

TEST(DataExtractorTest, GetFloat) {
  float expected = 4.0f;
  lldb::offset_t offset;

  {
    uint8_t buffer[] = {0x00, 0x00, 0x80, 0x40};
    DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                     sizeof(void *));

    offset = 0;
    EXPECT_DOUBLE_EQ(expected, LE.GetFloat(&offset));
    EXPECT_EQ(4U, offset);
  }

  {
    uint8_t buffer[] = {0x40, 0x80, 0x00, 0x00};
    DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig,
                     sizeof(void *));
    offset = 0;
    EXPECT_DOUBLE_EQ(expected, BE.GetFloat(&offset));
    EXPECT_EQ(4U, offset);
  }
}

TEST(DataExtractorTest, GetFloatUnaligned) {
  float expected = 4.0f;
  lldb::offset_t offset;

  {
    uint8_t buffer[] = {0x00, 0x00, 0x00, 0x80, 0x40};
    DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                     sizeof(void *));

    offset = 1;
    EXPECT_DOUBLE_EQ(expected, LE.GetFloat(&offset));
    EXPECT_EQ(5U, offset);
  }

  {
    uint8_t buffer[] = {0x00, 0x40, 0x80, 0x00, 0x00};
    DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig,
                     sizeof(void *));
    offset = 1;
    EXPECT_DOUBLE_EQ(expected, BE.GetFloat(&offset));
    EXPECT_EQ(5U, offset);
  }
}

TEST(DataExtractorTest, GetDouble) {
  if (sizeof(double) != 8)
    return;

  double expected = 4.0f;
  lldb::offset_t offset;

  {
    uint8_t buffer[] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x40};
    DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                     sizeof(void *));

    offset = 0;
    EXPECT_DOUBLE_EQ(expected, LE.GetDouble(&offset));
    EXPECT_EQ(8U, offset);
  }

  {
    uint8_t buffer[] = {0x40, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig,
                     sizeof(void *));
    offset = 0;
    EXPECT_DOUBLE_EQ(expected, BE.GetDouble(&offset));
    EXPECT_EQ(8U, offset);
  }
}

TEST(DataExtractorTest, GetDoubleUnaligned) {
  if (sizeof(double) != 8)
    return;

  float expected = 4.0f;
  lldb::offset_t offset;

  {
    uint8_t buffer[] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x40};
    DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                     sizeof(void *));

    offset = 1;
    EXPECT_DOUBLE_EQ(expected, LE.GetDouble(&offset));
    EXPECT_EQ(9U, offset);
  }

  {
    uint8_t buffer[] = {0x00, 0x40, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig,
                     sizeof(void *));
    offset = 1;
    EXPECT_DOUBLE_EQ(expected, BE.GetDouble(&offset));
    EXPECT_EQ(9U, offset);
  }
}

TEST(DataExtractorTest, GetU16Array) {
  DataExtractor LE(g_buffer, sizeof(g_buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(g_buffer, sizeof(g_buffer), lldb::eByteOrderBig,
                   sizeof(void *));
  UnalignedDest dest;
  lldb::offset_t offset;

  memset(&dest, g_fill, sizeof(dest));
  offset = 1;
  ASSERT_EQ(static_cast<void *>(dest.data), LE.GetU16(&offset, dest.data, 4));
  EXPECT_EQ(9U, offset);
  EXPECT_EQ(0x2301U, GetElement<uint16_t>(dest, 0));
  EXPECT_EQ(0x6745U, GetElement<uint16_t>(dest, 1));
  EXPECT_EQ(0xab89U, GetElement<uint16_t>(dest, 2));
  EXPECT_EQ(0xefcdU, GetElement<uint16_t>(dest, 3));
  EXPECT_EQ(sizeof(dest.data), FirstWrittenByte(dest, 4 * sizeof(uint16_t)));

  memset(&dest, g_fill, sizeof(dest));
  offset = 1;
  ASSERT_EQ(static_cast<void *>(dest.data), BE.GetU16(&offset, dest.data, 4));
  EXPECT_EQ(9U, offset);
  EXPECT_EQ(0x0123U, GetElement<uint16_t>(dest, 0));
  EXPECT_EQ(0x4567U, GetElement<uint16_t>(dest, 1));
  EXPECT_EQ(0x89abU, GetElement<uint16_t>(dest, 2));
  EXPECT_EQ(0xcdefU, GetElement<uint16_t>(dest, 3));
  EXPECT_EQ(sizeof(dest.data), FirstWrittenByte(dest, 4 * sizeof(uint16_t)));
}

TEST(DataExtractorTest, GetU32Array) {
  DataExtractor LE(g_buffer, sizeof(g_buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(g_buffer, sizeof(g_buffer), lldb::eByteOrderBig,
                   sizeof(void *));
  UnalignedDest dest;
  lldb::offset_t offset;

  memset(&dest, g_fill, sizeof(dest));
  offset = 1;
  ASSERT_EQ(static_cast<void *>(dest.data), LE.GetU32(&offset, dest.data, 2));
  EXPECT_EQ(9U, offset);
  EXPECT_EQ(0x67452301U, GetElement<uint32_t>(dest, 0));
  EXPECT_EQ(0xefcdab89U, GetElement<uint32_t>(dest, 1));
  EXPECT_EQ(sizeof(dest.data), FirstWrittenByte(dest, 2 * sizeof(uint32_t)));

  memset(&dest, g_fill, sizeof(dest));
  offset = 1;
  ASSERT_EQ(static_cast<void *>(dest.data), BE.GetU32(&offset, dest.data, 2));
  EXPECT_EQ(9U, offset);
  EXPECT_EQ(0x01234567U, GetElement<uint32_t>(dest, 0));
  EXPECT_EQ(0x89abcdefU, GetElement<uint32_t>(dest, 1));
  EXPECT_EQ(sizeof(dest.data), FirstWrittenByte(dest, 2 * sizeof(uint32_t)));
}

TEST(DataExtractorTest, GetU64Array) {
  DataExtractor LE(g_buffer, sizeof(g_buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(g_buffer, sizeof(g_buffer), lldb::eByteOrderBig,
                   sizeof(void *));
  UnalignedDest dest;
  lldb::offset_t offset;

  memset(&dest, g_fill, sizeof(dest));
  offset = 1;
  ASSERT_EQ(static_cast<void *>(dest.data), LE.GetU64(&offset, dest.data, 2));
  EXPECT_EQ(17U, offset);
  EXPECT_EQ(0xefcdab8967452301ULL, GetElement<uint64_t>(dest, 0));
  EXPECT_EQ(0x8877665544332211ULL, GetElement<uint64_t>(dest, 1));
  EXPECT_EQ(sizeof(dest.data), FirstWrittenByte(dest, 2 * sizeof(uint64_t)));

  memset(&dest, g_fill, sizeof(dest));
  offset = 1;
  ASSERT_EQ(static_cast<void *>(dest.data), BE.GetU64(&offset, dest.data, 2));
  EXPECT_EQ(17U, offset);
  EXPECT_EQ(0x0123456789abcdefULL, GetElement<uint64_t>(dest, 0));
  EXPECT_EQ(0x1122334455667788ULL, GetElement<uint64_t>(dest, 1));
  EXPECT_EQ(sizeof(dest.data), FirstWrittenByte(dest, 2 * sizeof(uint64_t)));
}

// The three tests below ask for one value more than the buffer holds. That has
// to fail, leave the offset unmodified and write nothing at all. The byte order
// does not matter: the bounds check rejects the read before any swapping
// happens.

TEST(DataExtractorTest, GetU16ArrayOutOfBounds) {
  DataExtractor data(g_buffer, sizeof(g_buffer), lldb::eByteOrderLittle,
                     sizeof(void *));
  UnalignedDest dest;
  memset(&dest, g_fill, sizeof(dest));

  lldb::offset_t offset = 1;
  EXPECT_EQ(nullptr, data.GetU16(&offset, dest.data, 9));
  EXPECT_EQ(1U, offset);
  EXPECT_EQ(sizeof(dest.data), FirstWrittenByte(dest, 0));
}

TEST(DataExtractorTest, GetU32ArrayOutOfBounds) {
  DataExtractor data(g_buffer, sizeof(g_buffer), lldb::eByteOrderLittle,
                     sizeof(void *));
  UnalignedDest dest;
  memset(&dest, g_fill, sizeof(dest));

  lldb::offset_t offset = 1;
  EXPECT_EQ(nullptr, data.GetU32(&offset, dest.data, 5));
  EXPECT_EQ(1U, offset);
  EXPECT_EQ(sizeof(dest.data), FirstWrittenByte(dest, 0));
}

TEST(DataExtractorTest, GetU64ArrayOutOfBounds) {
  DataExtractor data(g_buffer, sizeof(g_buffer), lldb::eByteOrderLittle,
                     sizeof(void *));
  UnalignedDest dest;
  memset(&dest, g_fill, sizeof(dest));

  lldb::offset_t offset = 1;
  EXPECT_EQ(nullptr, data.GetU64(&offset, dest.data, 3));
  EXPECT_EQ(1U, offset);
  EXPECT_EQ(sizeof(dest.data), FirstWrittenByte(dest, 0));
}

TEST(DataExtractorTest, GetLongDoubleOutOfRange) {
  uint8_t buffer[] = {0x01};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  lldb::offset_t offset = 0;
  EXPECT_EQ(0.0L, E.GetLongDouble(&offset));
  EXPECT_EQ(0U, offset);
}

TEST(DataExtractorTest, CopyByteOrderedDataOutOfRange) {
  uint8_t buffer[] = {0x01};
  DataExtractor E(buffer, sizeof buffer, lldb::eByteOrderLittle, 4);

  uint16_t dst = 0xffff;
  EXPECT_EQ(0U, E.CopyByteOrderedData(0, sizeof dst, &dst, sizeof dst,
                                      lldb::eByteOrderLittle));
  EXPECT_EQ(0xffff, dst);
}

TEST(DataExtractorTest, GetAPInt) {
  uint8_t buffer[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
                      0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10,
                      0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18};
  DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig, sizeof(void *));

  lldb::offset_t offset;

  // 1-byte read.
  offset = 0;
  auto val = LE.GetAPInt(&offset, 1);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(8U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(8, 0x01), *val);
  EXPECT_EQ(1U, offset);

  offset = 0;
  val = BE.GetAPInt(&offset, 1);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(8U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(8, 0x01), *val);
  EXPECT_EQ(1U, offset);

  // 7-byte read (non-power-of-two <= 8).
  offset = 0;
  val = LE.GetAPInt(&offset, 7);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(56U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(56, 0x07060504030201ULL), *val);
  EXPECT_EQ(7U, offset);

  offset = 0;
  val = BE.GetAPInt(&offset, 7);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(56U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(56, 0x01020304050607ULL), *val);
  EXPECT_EQ(7U, offset);

  // 8-byte read.
  offset = 0;
  val = LE.GetAPInt(&offset, 8);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(64U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(64, 0x0807060504030201ULL), *val);
  EXPECT_EQ(8U, offset);

  offset = 0;
  val = BE.GetAPInt(&offset, 8);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(64U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(64, 0x0102030405060708ULL), *val);
  EXPECT_EQ(8U, offset);

  // 10-byte read (non-multiple of 8 > 8).
  offset = 0;
  val = LE.GetAPInt(&offset, 10);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(80U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(80, "0a090807060504030201", 16), *val);
  EXPECT_EQ(10U, offset);

  offset = 0;
  val = BE.GetAPInt(&offset, 10);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(80U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(80, "0102030405060708090a", 16), *val);
  EXPECT_EQ(10U, offset);

  // 16-byte (128-bit) read.
  offset = 0;
  val = LE.GetAPInt(&offset, 16);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(128U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(128, "100f0e0d0c0b0a090807060504030201", 16), *val);
  EXPECT_EQ(16U, offset);

  offset = 0;
  val = BE.GetAPInt(&offset, 16);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(128U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(128, "0102030405060708090a0b0c0d0e0f10", 16), *val);
  EXPECT_EQ(16U, offset);

  // 16-byte (128-bit) read from an unaligned non-zero offset.
  offset = 1;
  val = LE.GetAPInt(&offset, 16);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(128U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(128, "11100f0e0d0c0b0a0908070605040302", 16), *val);
  EXPECT_EQ(17U, offset);

  offset = 1;
  val = BE.GetAPInt(&offset, 16);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(128U, val->getBitWidth());
  EXPECT_EQ(llvm::APInt(128, "02030405060708090a0b0c0d0e0f1011", 16), *val);
  EXPECT_EQ(17U, offset);

  // 24-byte (192-bit) read (> 2 words).
  offset = 0;
  val = LE.GetAPInt(&offset, 24);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(192U, val->getBitWidth());
  EXPECT_EQ(
      llvm::APInt(192, "1817161514131211100f0e0d0c0b0a090807060504030201", 16),
      *val);
  EXPECT_EQ(24U, offset);

  offset = 0;
  val = BE.GetAPInt(&offset, 24);
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(192U, val->getBitWidth());
  EXPECT_EQ(
      llvm::APInt(192, "0102030405060708090a0b0c0d0e0f101112131415161718", 16),
      *val);
  EXPECT_EQ(24U, offset);
}

TEST(DataExtractorTest, GetAPIntErrors) {
  uint8_t buffer[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
                      0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c};
  DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig, sizeof(void *));
  DataExtractor Invalid(buffer, sizeof(buffer), lldb::eByteOrderInvalid,
                        sizeof(void *));

  // Zero byte size.
  lldb::offset_t offset = 2;
  EXPECT_EQ(std::nullopt, LE.GetAPInt(&offset, 0));
  EXPECT_EQ(2U, offset);

  // Out-of-bounds 128-bit read leaves offset untouched for both LE and BE.
  offset = 0;
  EXPECT_EQ(std::nullopt, LE.GetAPInt(&offset, 16));
  EXPECT_EQ(0U, offset);

  offset = 0;
  EXPECT_EQ(std::nullopt, BE.GetAPInt(&offset, 16));
  EXPECT_EQ(0U, offset);

  offset = 4;
  EXPECT_EQ(std::nullopt, LE.GetAPInt(&offset, 9));
  EXPECT_EQ(4U, offset);

  offset = 4;
  EXPECT_EQ(std::nullopt, BE.GetAPInt(&offset, 9));
  EXPECT_EQ(4U, offset);

  // Invalid byte order leaves offset untouched.
  offset = 0;
  EXPECT_EQ(std::nullopt, Invalid.GetAPInt(&offset, 8));
  EXPECT_EQ(0U, offset);
}

TEST(DataExtractorTest, GetAPSInt128) {
  // INT128_MIN in little-endian (MSB at index 15) and big-endian (MSB at 0).
  uint8_t min_le[16] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80};
  uint8_t min_be[16] = {0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
  DataExtractor LE(min_le, sizeof(min_le), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(min_be, sizeof(min_be), lldb::eByteOrderBig, sizeof(void *));

  auto to_decimal = [](const llvm::APSInt &v) {
    llvm::SmallString<48> str;
    v.toString(str, 10);
    return std::string(str);
  };

  for (const DataExtractor *DE : {&LE, &BE}) {
    lldb::offset_t offset = 0;
    auto sval = DE->GetAPSInt(&offset, 16, /*is_signed=*/true);
    ASSERT_TRUE(sval.has_value());
    EXPECT_EQ(16U, offset);
    EXPECT_TRUE(sval->isSigned());
    EXPECT_TRUE(sval->isNegative());
    EXPECT_EQ(128U, sval->getBitWidth());
    EXPECT_EQ("-170141183460469231731687303715884105728", to_decimal(*sval));

    offset = 0;
    auto uval = DE->GetAPSInt(&offset, 16, /*is_signed=*/false);
    ASSERT_TRUE(uval.has_value());
    EXPECT_EQ(16U, offset);
    EXPECT_TRUE(uval->isUnsigned());
    EXPECT_FALSE(uval->isNegative());
    EXPECT_EQ(128U, uval->getBitWidth());
    EXPECT_EQ("170141183460469231731687303715884105728", to_decimal(*uval));
  }

  // All ones: -1 signed, UINT128_MAX unsigned.
  uint8_t all_ones[16];
  memset(all_ones, 0xff, sizeof(all_ones));
  DataExtractor OnesLE(all_ones, sizeof(all_ones), lldb::eByteOrderLittle,
                       sizeof(void *));
  DataExtractor OnesBE(all_ones, sizeof(all_ones), lldb::eByteOrderBig,
                       sizeof(void *));

  for (const DataExtractor *DE : {&OnesLE, &OnesBE}) {
    lldb::offset_t offset = 0;
    auto sval = DE->GetAPSInt(&offset, 16, /*is_signed=*/true);
    ASSERT_TRUE(sval.has_value());
    EXPECT_EQ("-1", to_decimal(*sval));

    offset = 0;
    auto uval = DE->GetAPSInt(&offset, 16, /*is_signed=*/false);
    ASSERT_TRUE(uval.has_value());
    EXPECT_EQ("340282366920938463463374607431768211455", to_decimal(*uval));
  }
}

TEST(DataExtractorTest, GetAPIntAndAPSIntBitfield128) {
  uint8_t buffer[16] = {0x01, 0x82, 0x03, 0x04, 0x05, 0x06, 0x07, 0x88,
                        0x09, 0x9a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0xf0};
  DataExtractor LE(buffer, sizeof(buffer), lldb::eByteOrderLittle,
                   sizeof(void *));
  DataExtractor BE(buffer, sizeof(buffer), lldb::eByteOrderBig, sizeof(void *));

  const llvm::APInt full_le(128, "f00f0e0d0c0b9a098807060504038201", 16);
  const llvm::APInt full_be(128, "0182030405060788099a0b0c0d0e0ff0", 16);

  lldb::offset_t offset;

  // bitfield_bit_size == 0 extracts the full 128-bit value.
  offset = 0;
  auto uval = LE.GetAPIntBitfield(&offset, 16, 0, 5);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(full_le, *uval);
  EXPECT_EQ(16U, offset);

  offset = 0;
  uval = BE.GetAPIntBitfield(&offset, 16, 0, 5);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(full_be, *uval);
  EXPECT_EQ(16U, offset);

  // Full 128-bit bitfield.
  offset = 0;
  auto sval = LE.GetAPSIntBitfield(&offset, 16, 128, 0, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(full_le, *sval);
  EXPECT_TRUE(sval->isSigned());
  EXPECT_EQ(16U, offset);

  offset = 0;
  sval = BE.GetAPSIntBitfield(&offset, 16, 128, 0, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(full_be, *sval);
  EXPECT_TRUE(sval->isSigned());
  EXPECT_EQ(16U, offset);

  // 8-bit bitfield at offset 8 (value 0x82 in both LE and BE).
  offset = 0;
  uval = LE.GetAPIntBitfield(&offset, 16, 8, 8);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(llvm::APInt(128, 0x82), *uval);
  EXPECT_EQ(16U, offset);

  offset = 0;
  uval = BE.GetAPIntBitfield(&offset, 16, 8, 8);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(llvm::APInt(128, 0x82), *uval);
  EXPECT_EQ(16U, offset);

  offset = 0;
  sval = LE.GetAPSIntBitfield(&offset, 16, 8, 8, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(llvm::APInt(128, "ffffffffffffffffffffffffffffff82", 16), *sval);
  EXPECT_EQ(16U, offset);

  offset = 0;
  sval = BE.GetAPSIntBitfield(&offset, 16, 8, 8, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(llvm::APInt(128, "ffffffffffffffffffffffffffffff82", 16), *sval);
  EXPECT_EQ(16U, offset);

  // 16-bit bitfield crossing the 64-bit word boundary (offset 60).
  offset = 0;
  uval = LE.GetAPIntBitfield(&offset, 16, 16, 60);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(llvm::APInt(128, 0xa098), *uval);

  offset = 0;
  sval = LE.GetAPSIntBitfield(&offset, 16, 16, 60, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(llvm::APInt(128, "ffffffffffffffffffffffffffffa098", 16), *sval);

  offset = 0;
  uval = BE.GetAPIntBitfield(&offset, 16, 16, 60);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(llvm::APInt(128, 0x8099), *uval);

  offset = 0;
  sval = BE.GetAPSIntBitfield(&offset, 16, 16, 60, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(llvm::APInt(128, "ffffffffffffffffffffffffffff8099", 16), *sval);

  // 72-bit bitfield (> 64 bits) at offset 4.
  offset = 0;
  uval = LE.GetAPIntBitfield(&offset, 16, 72, 4);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(llvm::APInt(128, "00000000000000a09880706050403820", 16), *uval);

  offset = 0;
  sval = LE.GetAPSIntBitfield(&offset, 16, 72, 4, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(llvm::APInt(128, "ffffffffffffffa09880706050403820", 16), *sval);

  offset = 0;
  uval = BE.GetAPIntBitfield(&offset, 16, 72, 4);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(llvm::APInt(128, "00000000000000182030405060788099", 16), *uval);

  offset = 0;
  sval = BE.GetAPSIntBitfield(&offset, 16, 72, 4, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(llvm::APInt(128, "00000000000000182030405060788099", 16), *sval);

  // 1-bit bitfield with bit set (1 unsigned, -1 signed).
  offset = 0;
  uval = LE.GetAPIntBitfield(&offset, 16, 1, 0);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(llvm::APInt(128, 1), *uval);

  offset = 0;
  sval = LE.GetAPSIntBitfield(&offset, 16, 1, 0, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(llvm::APInt::getAllOnes(128), *sval);

  offset = 0;
  uval = BE.GetAPIntBitfield(&offset, 16, 1, 7);
  ASSERT_TRUE(uval.has_value());
  EXPECT_EQ(llvm::APInt(128, 1), *uval);

  offset = 0;
  sval = BE.GetAPSIntBitfield(&offset, 16, 1, 7, /*is_signed=*/true);
  ASSERT_TRUE(sval.has_value());
  EXPECT_EQ(llvm::APInt::getAllOnes(128), *sval);

  // Out-of-range bitfield parameters leave offset unmodified.
  offset = 0;
  EXPECT_EQ(std::nullopt, LE.GetAPIntBitfield(&offset, 16, 129, 0));
  EXPECT_EQ(0U, offset);

  offset = 0;
  EXPECT_EQ(std::nullopt, LE.GetAPIntBitfield(&offset, 16, 16, 120));
  EXPECT_EQ(0U, offset);

  offset = 0;
  EXPECT_EQ(std::nullopt,
            LE.GetAPSIntBitfield(&offset, 16, 1, UINT32_MAX, true));
  EXPECT_EQ(0U, offset);

  offset = 0;
  EXPECT_EQ(std::nullopt, BE.GetAPSIntBitfield(&offset, 16, 16, 120, false));
  EXPECT_EQ(0U, offset);
}
