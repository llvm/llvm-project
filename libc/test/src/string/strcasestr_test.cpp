//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for strcasestr.
///
//===----------------------------------------------------------------------===//

#include "src/string/strcasestr.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcStrCaseStrTest, NeedleNotInHaystack) {
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("abcd", "e"), nullptr);
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("ABCD", "e"), nullptr);
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("abcd", "E"), nullptr);
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("ABCD", "E"), nullptr);
}

TEST(LlvmLibcStrCaseStrTest, NeedleInMiddle) {
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("abcdefghi", "def"), "defghi");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("ABCDEFGHI", "def"), "DEFGHI");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("abcdefghi", "DEF"), "defghi");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("ABCDEFGHI", "DEF"), "DEFGHI");
}

TEST(LlvmLibcStrCaseStrTest, PeriodicAndOverlappingNeedles) {
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("bBaBaBaB", "AbAbAb"), "aBaBaB");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("bBaBaBaCaBaBaB", "AbAbAb"),
               "aBaBaB");
  EXPECT_EQ(LIBC_NAMESPACE::strcasestr("bBaBaBaC", "AbAbAb"), nullptr);
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("bBaBaBaBaBxyz", "AbAbAb"),
               "aBaBaBaBxyz");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("xXaBaAaBaAaB", "AaAbAaAb"),
               "aAaBaAaB");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("xBaBcAbAbCaB", "aBaBcAb"),
               "AbAbCaB");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("xAaAaBaAaA", "bAaAa"), "BaAaA");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("aAaAaAaAaB", "AaAaB"), "AaAaB");
  EXPECT_EQ(LIBC_NAMESPACE::strcasestr("aAaAaAaAaA", "AaAaB"), nullptr);
}

TEST(LlvmLibcStrCaseStrTest, EmptyAndSingleCharacterNeedles) {
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("AbCd", ""), "AbCd");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("", ""), "");
  EXPECT_EQ(LIBC_NAMESPACE::strcasestr("", "a"), nullptr);
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("aBcDeF", "d"), "DeF");
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("aBcDeF", "F"), "F");
  EXPECT_EQ(LIBC_NAMESPACE::strcasestr("aBcDeF", "z"), nullptr);
}

TEST(LlvmLibcStrCaseStrTest, NonAlphaAndHighBitCharacters) {
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("aB[\\]^_cD", "[\\]^_"), "[\\]^_cD");
  EXPECT_EQ(LIBC_NAMESPACE::strcasestr("aB[\\]^_cD", "{|}~"), nullptr);

  constexpr char haystack[] = "\x80\xff\x7f\x80\xff\x81";
  constexpr char needle[] = "\x80\xff\x81";
  EXPECT_EQ(
      static_cast<const char *>(LIBC_NAMESPACE::strcasestr(haystack, needle)),
      haystack + 3);
}
