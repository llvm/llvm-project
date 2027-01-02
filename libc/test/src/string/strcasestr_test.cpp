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

#include "hdr/types/size_t.h"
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

TEST(LlvmLibcStrCaseStrTest, LazyChunkBoundariesAndRepetitiveInputs) {
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("aBaCaDaE", "Ae"), "aE");
  EXPECT_EQ(LIBC_NAMESPACE::strcasestr("a", "Ab"), nullptr);
  EXPECT_EQ(LIBC_NAMESPACE::strcasestr("aB", "AbC"), nullptr);
  EXPECT_STREQ(LIBC_NAMESPACE::strcasestr("xXxX1a2B3yYy", "1A2b3"), "1a2B3yYy");

  constexpr size_t HAYSTACK_LEN = 3072;
  static char haystack[HAYSTACK_LEN + 1];
  for (size_t i = 0; i < HAYSTACK_LEN; ++i)
    haystack[i] = (i & 1) ? 'A' : 'a';
  haystack[HAYSTACK_LEN] = '\0';

  EXPECT_EQ(LIBC_NAMESPACE::strcasestr(haystack, "AaAaAb"), nullptr);
  haystack[2600] = 'B';
  EXPECT_EQ(LIBC_NAMESPACE::strcasestr(haystack, "AaAaAb"), haystack + 2595);

  // Left-half mismatch step and periodic/non-periodic transitions starting at
  // haystack[0] == needle[0] (case-folded).
  {
    constexpr char h1[] = "aBbAaBaA";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::strcasestr(h1, "AaBaA")),
        h1 + 3);
    EXPECT_EQ(LIBC_NAMESPACE::strcasestr("aAaAaA", "AbAaA"), nullptr);
    constexpr char h2[] = "bBaAaA";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::strcasestr(h2, "BaAaA")),
        h2 + 1);
  }

  // Needle longer than INITIAL_CHUNK_SIZE (256) so `need > base_chunk` runs.
  {
    constexpr size_t LONG_N = 300;
    static char long_needle[LONG_N + 1];
    static char long_haystack[2 * LONG_N + 1];
    long_needle[0] = 'B';
    for (size_t i = 1; i < LONG_N; ++i)
      long_needle[i] = (i & 1) ? 'a' : 'A';
    long_needle[LONG_N] = '\0';

    long_haystack[0] = 'b';
    for (size_t i = 1; i < LONG_N; ++i)
      long_haystack[i] = (i & 1) ? 'A' : 'a';
    long_haystack[271] = 'C';
    for (size_t i = 0; i < LONG_N; ++i)
      long_haystack[LONG_N + i] = (i == 0) ? 'b' : ((i & 1) ? 'A' : 'a');
    long_haystack[2 * LONG_N] = '\0';

    EXPECT_EQ(LIBC_NAMESPACE::strcasestr(long_haystack, long_needle),
              long_haystack + LONG_N);
  }
}
