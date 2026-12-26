//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for mbrtoc16
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/types/char16_t.h"
#include "hdr/types/mbstate_t.h"
#include "src/__support/wchar/mbstate.h"
#include "src/string/memset.h"
#include "src/uchar/mbrtoc16.h"
#include "src/wchar/mbsinit.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/Test.h"

using LlvmLibcMBRToC16Test = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcMBRToC16Test, OneByte) {
  const char *ch = "A";
  char16_t dest[2];
  // Testing if it works with nullptr mbstate_t
  mbstate_t *mb = nullptr;
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 1, mb);
  ASSERT_EQ(static_cast<char>(*dest), 'A');
  ASSERT_EQ(static_cast<int>(n), 1);
  ASSERT_ERRNO_SUCCESS();

  // Should fail since we have not read enough
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 0, mb);
  ASSERT_EQ(static_cast<int>(n), -2);
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcMBRToC16Test, TwoByte) {
  const char ch[2] = {static_cast<char>(0xC2),
                      static_cast<char>(0x8E)}; //  car symbol
  char16_t dest[2];
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 2, &mb);
  ASSERT_EQ(static_cast<int>(*dest), 142);
  ASSERT_EQ(static_cast<int>(n), 2);
  ASSERT_ERRNO_SUCCESS();

  // Should fail since we have not read enough
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 1, &mb);
  ASSERT_EQ(static_cast<int>(n), -2);
  // Should pass after reading one more byte
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch + 1, 1, &mb);
  ASSERT_EQ(static_cast<int>(n), 1);
  ASSERT_EQ(static_cast<int>(*dest), 142);
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcMBRToC16Test, ThreeByte) {
  const char ch[3] = {static_cast<char>(0xE2), static_cast<char>(0x88),
                      static_cast<char>(0x91)}; // ∑ sigma symbol
  char16_t dest[2];
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 3, &mb);
  ASSERT_EQ(static_cast<int>(*dest), 8721);
  ASSERT_EQ(static_cast<int>(n), 3);
  ASSERT_ERRNO_SUCCESS();

  // Should fail since we have not read enough
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 1, &mb);
  ASSERT_EQ(static_cast<int>(n), -2);
  ASSERT_ERRNO_SUCCESS();
  // Should pass after reading two more bytes
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch + 1, 2, &mb);
  ASSERT_EQ(static_cast<int>(n), 2);
  ASSERT_EQ(static_cast<int>(*dest), 8721);
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcMBRToC16Test, FourByte) {
  const char ch[4] = {static_cast<char>(0xF0), static_cast<char>(0x9F),
                      static_cast<char>(0xA4),
                      static_cast<char>(0xA1)}; // 🤡 clown emoji
  char16_t dest[2];
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 4, &mb);
  ASSERT_EQ(static_cast<int>(*dest), 55358);
  ASSERT_EQ(static_cast<int>(n), 4);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&mb) != 0);
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 4, &mb);
  ASSERT_EQ(static_cast<int>(*dest), 56609);
  ASSERT_EQ(static_cast<int>(n), -3);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&mb) != 0);
  // Should fail since we have not read enough
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 2, &mb);
  ASSERT_EQ(static_cast<int>(n), -2);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&mb) != 0);
  // Should pass after reading two more bytes
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch + 2, 2, &mb);
  ASSERT_EQ(static_cast<int>(n), 2);
  ASSERT_EQ(static_cast<int>(*dest), 55358);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&mb) != 0);
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 4, &mb);
  ASSERT_EQ(static_cast<int>(*dest), 56609);
  ASSERT_EQ(static_cast<int>(n), -3);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&mb) != 0);
}

TEST_F(LlvmLibcMBRToC16Test, InvalidByte) {
  const char ch[1] = {static_cast<char>(0x80)};
  char16_t dest[2];
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 1, &mb);
  ASSERT_EQ(static_cast<int>(n), -1);
  ASSERT_ERRNO_EQ(EILSEQ);
}

TEST_F(LlvmLibcMBRToC16Test, InvalidMultiByte) {
  const char ch[4] = {static_cast<char>(0x80), static_cast<char>(0x00),
                      static_cast<char>(0x80),
                      static_cast<char>(0x00)}; // invalid sequence of bytes
  char16_t dest[2];
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));
  // Trying to push all 4 should error
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 4, &mb);
  ASSERT_EQ(static_cast<int>(n), -1);
  ASSERT_ERRNO_EQ(EILSEQ);
  // Trying to push just the first one should error
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 1, &mb);
  ASSERT_EQ(static_cast<int>(n), -1);
  ASSERT_ERRNO_EQ(EILSEQ);
  // Trying to push the second and third should correspond to null wc
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch + 1, 2, &mb);
  ASSERT_EQ(static_cast<int>(n), 0);
  ASSERT_TRUE(*dest == u'\0');
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcMBRToC16Test, InvalidLastByte) {
  // Last byte is invalid since it does not have correct starting sequence.
  // 0xC0 --> 11000000 starting sequence should be 10xxxxxx
  const char ch[4] = {static_cast<char>(0xF1), static_cast<char>(0x80),
                      static_cast<char>(0x80), static_cast<char>(0xC0)};
  char16_t dest[2];
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));
  // Trying to push all 4 should error
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 4, &mb);
  ASSERT_EQ(static_cast<int>(n), -1);
  ASSERT_ERRNO_EQ(EILSEQ);
}

TEST_F(LlvmLibcMBRToC16Test, ValidTwoByteWithExtraRead) {
  const char ch[3] = {static_cast<char>(0xC2), static_cast<char>(0x8E),
                      static_cast<char>(0x80)};
  char16_t dest[2];
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));
  // Trying to push all 3 should return valid 2 byte
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 3, &mb);
  ASSERT_EQ(static_cast<int>(n), 2);
  ASSERT_EQ(static_cast<int>(*dest), 142);
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcMBRToC16Test, TwoValidTwoBytes) {
  const char ch[4] = {static_cast<char>(0xC2), static_cast<char>(0x8E),
                      static_cast<char>(0xC7), static_cast<char>(0x8C)};
  char16_t dest[2];
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));
  // mbstate should reset after reading first one
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 2, &mb);
  ASSERT_EQ(static_cast<int>(n), 2);
  ASSERT_EQ(static_cast<int>(*dest), 142);
  ASSERT_ERRNO_SUCCESS();
  n = LIBC_NAMESPACE::mbrtoc16(dest + 1, ch + 2, 2, &mb);
  ASSERT_EQ(static_cast<int>(n), 2);
  ASSERT_EQ(static_cast<int>(*(dest + 1)), 460);
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcMBRToC16Test, NullString) {
  const char ch[5] = {static_cast<char>(0xF0), static_cast<char>(0x9F),
                      static_cast<char>(0xA4), static_cast<char>(0xA1),
                      '\0'}; // 🤡 clown emoji, then null terminator
  char16_t dest[2] = {u'O', u'K'};
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));

  // reading on nullptr should return 0
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, nullptr, 2, &mb);
  ASSERT_EQ(static_cast<int>(n), 0);
  ASSERT_TRUE(dest[0] == u'O');
  ASSERT_ERRNO_SUCCESS();

  // put into PUSHING state
  n = LIBC_NAMESPACE::mbrtoc16(nullptr, ch, 1, &mb);
  ASSERT_EQ(static_cast<int>(n), -2);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&mb) != 0);
  // reading on nullptr should return -1 with EILSEQ
  n = LIBC_NAMESPACE::mbrtoc16(dest, nullptr, 2, &mb);
  ASSERT_EQ(static_cast<int>(n), -1);
  ASSERT_TRUE(dest[0] == u'O');
  ASSERT_ERRNO_EQ(EILSEQ);
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&mb) != 0);

  // put into POPPING state
  n = LIBC_NAMESPACE::mbrtoc16(nullptr, ch, 4, &mb);
  ASSERT_EQ(static_cast<int>(n), 4);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&mb) != 0);
  // reading on nullptr should return -3
  n = LIBC_NAMESPACE::mbrtoc16(dest, nullptr, 2, &mb);
  ASSERT_EQ(static_cast<int>(n), -3);
  ASSERT_TRUE(dest[0] == u'O');
  ASSERT_ERRNO_SUCCESS();
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&mb) != 0);

  // reading a null terminator should return 0
  n = LIBC_NAMESPACE::mbrtoc16(dest, ch + 4, 1, &mb);
  ASSERT_EQ(static_cast<int>(n), 0);
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcMBRToC16Test, NullDest) {
  const char ch[4] = {static_cast<char>(0xF0), static_cast<char>(0x9F),
                      static_cast<char>(0xA4),
                      static_cast<char>(0xA1)}; // 🤡 clown emoji
  mbstate_t mb;
  LIBC_NAMESPACE::memset(&mb, 0, sizeof(mbstate_t));
  // reading nullptr should return correct size
  size_t n = LIBC_NAMESPACE::mbrtoc16(nullptr, ch, 10, &mb);
  ASSERT_EQ(static_cast<int>(n), 4);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&mb) != 0);
  // should return -3
  n = LIBC_NAMESPACE::mbrtoc16(nullptr, ch, 0, &mb);
  ASSERT_EQ(static_cast<int>(n), -3);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&mb) != 0);
}

TEST_F(LlvmLibcMBRToC16Test, InvalidMBState) {
  const char ch[4] = {static_cast<char>(0xC2), static_cast<char>(0x8E),
                      static_cast<char>(0xC7), static_cast<char>(0x8C)};
  char16_t dest[2] = {u'O', u'K'};
  mbstate_t *mb;
  LIBC_NAMESPACE::internal::mbstate inv;
  inv.total_bytes = 6;
  mb = reinterpret_cast<mbstate_t *>(&inv);
  // invalid mbstate should error
  size_t n = LIBC_NAMESPACE::mbrtoc16(dest, ch, 2, mb);
  ASSERT_EQ(static_cast<int>(n), -1);
  ASSERT_ERRNO_EQ(EINVAL);
}
