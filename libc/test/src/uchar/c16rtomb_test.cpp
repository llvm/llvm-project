//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for c16rtomb
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/types/char16_t.h"
#include "hdr/types/mbstate_t.h"
#include "src/__support/wchar/mbstate.h"
#include "src/string/memset.h"
#include "src/uchar/c16rtomb.h"
#include "src/wchar/mbsinit.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/Test.h"

using LlvmLibcC16RToMBTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcC16RToMBTest, OneByte) {
  mbstate_t state;
  LIBC_NAMESPACE::memset(&state, 0, sizeof(mbstate_t));
  char16_t c16 = u'U';
  char mb[4];
  size_t cnt = LIBC_NAMESPACE::c16rtomb(mb, c16, &state);
  ASSERT_EQ(cnt, static_cast<size_t>(1));
  ASSERT_EQ(mb[0], 'U');
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcC16RToMBTest, TwoByte) {
  mbstate_t state;
  LIBC_NAMESPACE::memset(&state, 0, sizeof(mbstate_t));
  // testing utf16: 0xff -> utf8: 0xc3 0xbf
  char16_t c16 = 0xff;
  char mb[4];
  size_t cnt = LIBC_NAMESPACE::c16rtomb(mb, c16, &state);
  ASSERT_EQ(cnt, static_cast<size_t>(2));
  ASSERT_EQ(mb[0], static_cast<char>(0xc3));
  ASSERT_EQ(mb[1], static_cast<char>(0xbf));
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcC16RToMBTest, ThreeByte) {
  mbstate_t state;
  LIBC_NAMESPACE::memset(&state, 0, sizeof(mbstate_t));
  // testing utf16: 0xac15 -> utf8: 0xea 0xb0 0x95
  char16_t c16 = 0xac15;
  char mb[4];
  size_t cnt = LIBC_NAMESPACE::c16rtomb(mb, c16, &state);
  ASSERT_EQ(cnt, static_cast<size_t>(3));
  ASSERT_EQ(mb[0], static_cast<char>(0xea));
  ASSERT_EQ(mb[1], static_cast<char>(0xb0));
  ASSERT_EQ(mb[2], static_cast<char>(0x95));
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcC16RToMBTest, FourByte) {
  mbstate_t state;
  LIBC_NAMESPACE::memset(&state, 0, sizeof(mbstate_t));
  // testing utf16: 0xd83e 0xdd21 -> utf8: 0xf0 0x9f 0xa4 0xa1
  char16_t c16 = 0xd83e;
  char mb[4] = {'x', 'x', 'x', 'x'};
  size_t cnt = LIBC_NAMESPACE::c16rtomb(mb, c16, &state);
  ASSERT_EQ(cnt, static_cast<size_t>(0));
  ASSERT_EQ(mb[0], 'x');
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&state) != 0);
  c16 = 0xdd21;
  cnt = LIBC_NAMESPACE::c16rtomb(mb, c16, &state);
  ASSERT_EQ(cnt, static_cast<size_t>(4));
  ASSERT_EQ(mb[0], static_cast<char>(0xf0));
  ASSERT_EQ(mb[1], static_cast<char>(0x9f));
  ASSERT_EQ(mb[2], static_cast<char>(0xa4));
  ASSERT_EQ(mb[3], static_cast<char>(0xa1));
  ASSERT_ERRNO_SUCCESS();
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&state) != 0);
}

TEST_F(LlvmLibcC16RToMBTest, NullString) {
  mbstate_t state;
  LIBC_NAMESPACE::memset(&state, 0, sizeof(mbstate_t));
  char16_t c16 = 0xff;
  char mb[4];

  // should be equivalent to the call c16rtomb(buf, u'\0', state)
  size_t cnt1 = LIBC_NAMESPACE::c16rtomb(nullptr, c16, &state);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&state) != 0);
  size_t cnt2 = LIBC_NAMESPACE::c16rtomb(mb, u'\0', &state);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&state) != 0);
  ASSERT_EQ(cnt1, cnt2);

  // put into PUSHING state
  cnt1 = LIBC_NAMESPACE::c16rtomb(mb, 0xd83e, &state);
  ASSERT_EQ(cnt1, static_cast<size_t>(0));
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&state) != 0);
  // should be equivalent to the call c16rtomb(buf, u'\0', state)
  cnt1 = LIBC_NAMESPACE::c16rtomb(nullptr, 0xdd21, &state);
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&state) != 0);
  ASSERT_EQ(cnt1, static_cast<size_t>(-1));
  ASSERT_ERRNO_EQ(EILSEQ);
  // put into PUSHING state
  cnt2 = LIBC_NAMESPACE::c16rtomb(mb, 0xd83e, &state);
  ASSERT_EQ(cnt2, static_cast<size_t>(0));
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&state) != 0);
  cnt2 = LIBC_NAMESPACE::c16rtomb(mb, u'\0', &state);
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&state) != 0);
  ASSERT_EQ(cnt2, static_cast<size_t>(-1));
  ASSERT_ERRNO_EQ(EILSEQ);
}

TEST_F(LlvmLibcC16RToMBTest, NullState) {
  char16_t c16 = u'A';
  char mb[4];
  size_t cnt = LIBC_NAMESPACE::c16rtomb(mb, c16, nullptr);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_EQ(cnt, static_cast<size_t>(1));
}

TEST_F(LlvmLibcC16RToMBTest, InvalidMBState) {
  mbstate_t *state;
  LIBC_NAMESPACE::internal::mbstate inv;
  inv.total_bytes = 6;
  state = reinterpret_cast<mbstate_t *>(&inv);
  char16_t c16 = u'A';
  char mb[4];
  size_t cnt = LIBC_NAMESPACE::c16rtomb(mb, c16, state);
  ASSERT_EQ(cnt, static_cast<size_t>(-1));
  ASSERT_ERRNO_EQ(EINVAL);
}

TEST_F(LlvmLibcC16RToMBTest, InvalidU16char) {
  mbstate_t state;
  LIBC_NAMESPACE::memset(&state, 0, sizeof(mbstate_t));
  char16_t c16 = 0xdc00;
  char mb[4];
  size_t cnt = LIBC_NAMESPACE::c16rtomb(mb, c16, &state);
  ASSERT_EQ(cnt, static_cast<size_t>(-1));
  ASSERT_ERRNO_EQ(EILSEQ);
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&state) != 0);
}

TEST_F(LlvmLibcC16RToMBTest, HighSurrogateThenNull) {
  mbstate_t state;
  LIBC_NAMESPACE::memset(&state, 0, sizeof(mbstate_t));
  char16_t c16 = 0xd83e;
  char mb[4] = {'x', 'x', 'x', 'x'};
  // put into PUSHING state
  size_t cnt = LIBC_NAMESPACE::c16rtomb(mb, c16, &state);
  ASSERT_EQ(cnt, static_cast<size_t>(0));
  ASSERT_ERRNO_SUCCESS();
  ASSERT_FALSE(LIBC_NAMESPACE::mbsinit(&state) != 0);
  ASSERT_EQ(mb[0], 'x');
  // high surrogate then null -> EILSEQ
  cnt = LIBC_NAMESPACE::c16rtomb(mb, u'\0', &state);
  ASSERT_EQ(cnt, static_cast<size_t>(-1));
  ASSERT_ERRNO_EQ(EILSEQ);
  ASSERT_TRUE(LIBC_NAMESPACE::mbsinit(&state) != 0);
  ASSERT_EQ(mb[0], 'x');
}
