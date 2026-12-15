//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for towctrans.
///
//===----------------------------------------------------------------------===//

#include "hdr/types/wctrans_t.h"
#include "hdr/types/wint_t.h"
#include "hdr/wchar_macros.h"
#include "src/__support/wctype_utils.h"
#include "src/wctype/towctrans.h"
#include "src/wctype/wctrans.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcTowctrans, LowercaseConversion) {
  wctrans_t desc = LIBC_NAMESPACE::wctrans("tolower");
  ASSERT_NE(desc, static_cast<wctrans_t>(0));

  for (wint_t c = L'A'; c <= L'Z'; ++c) {
    EXPECT_EQ(LIBC_NAMESPACE::towctrans(c, desc),
              static_cast<wint_t>(c - L'A' + L'a'));
  }
}

TEST(LlvmLibcTowctrans, UppercaseConversion) {
  wctrans_t desc = LIBC_NAMESPACE::wctrans("toupper");
  ASSERT_NE(desc, static_cast<wctrans_t>(0));

  for (wint_t c = L'a'; c <= L'z'; ++c) {
    EXPECT_EQ(LIBC_NAMESPACE::towctrans(c, desc),
              static_cast<wint_t>(c - L'a' + L'A'));
  }
}

TEST(LlvmLibcTowctrans, AllAsciiCharacters) {
  wctrans_t lower = LIBC_NAMESPACE::wctrans("tolower");
  wctrans_t upper = LIBC_NAMESPACE::wctrans("toupper");

  ASSERT_NE(lower, static_cast<wctrans_t>(0));
  ASSERT_NE(upper, static_cast<wctrans_t>(0));

  for (wint_t c = 0; c < 128; ++c) {
    wint_t expected_lower = c >= L'A' && c <= L'Z' ? c - L'A' + L'a' : c;

    wint_t expected_upper = c >= L'a' && c <= L'z' ? c - L'a' + L'A' : c;

    EXPECT_EQ(LIBC_NAMESPACE::towctrans(c, lower), expected_lower);

    EXPECT_EQ(LIBC_NAMESPACE::towctrans(c, upper), expected_upper);
  }
}

TEST(LlvmLibcTowctrans, NullCharacter) {
  wctrans_t lower = LIBC_NAMESPACE::wctrans("tolower");
  wctrans_t upper = LIBC_NAMESPACE::wctrans("toupper");

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\0', lower),
            static_cast<wint_t>(L'\0'));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\0', upper),
            static_cast<wint_t>(L'\0'));
}

TEST(LlvmLibcTowctrans, WideEndOfFile) {
  wctrans_t lower = LIBC_NAMESPACE::wctrans("tolower");
  wctrans_t upper = LIBC_NAMESPACE::wctrans("toupper");

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(WEOF, lower), static_cast<wint_t>(WEOF));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(WEOF, upper), static_cast<wint_t>(WEOF));
}

#if LIBC_CONF_WCTYPE_MODE == LIBC_WCTYPE_MODE_UTF8

TEST(LlvmLibcTowctrans, NonAsciiUtf8) {
  wctrans_t lower = LIBC_NAMESPACE::wctrans("tolower");
  wctrans_t upper = LIBC_NAMESPACE::wctrans("toupper");

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u00C9', lower),
            static_cast<wint_t>(L'\u00E9'));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u00E9', upper),
            static_cast<wint_t>(L'\u00C9'));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u0391', lower),
            static_cast<wint_t>(L'\u03B1'));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u03B1', upper),
            static_cast<wint_t>(L'\u0391'));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u0410', lower),
            static_cast<wint_t>(L'\u0430'));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u0430', upper),
            static_cast<wint_t>(L'\u0410'));
}

#endif

#if LIBC_CONF_WCTYPE_MODE == LIBC_WCTYPE_MODE_ASCII

TEST(LlvmLibcTowctrans, NonAsciiUnchanged) {
  wctrans_t lower = LIBC_NAMESPACE::wctrans("tolower");
  wctrans_t upper = LIBC_NAMESPACE::wctrans("toupper");

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u00C9', lower),
            static_cast<wint_t>(L'\u00C9'));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u00E9', upper),
            static_cast<wint_t>(L'\u00E9'));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u0391', lower),
            static_cast<wint_t>(L'\u0391'));

  EXPECT_EQ(LIBC_NAMESPACE::towctrans(L'\u03B1', upper),
            static_cast<wint_t>(L'\u03B1'));
}

#endif
