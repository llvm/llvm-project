//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for strstr.
///
//===----------------------------------------------------------------------===//

#include "hdr/types/size_t.h"
#include "src/string/strstr.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcStrStrTest, NeedleNotInHaystack) {
  const char *haystack = "12345";
  const char *needle = "a";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), nullptr);
}

TEST(LlvmLibcStrStrTest, NeedleIsEmptyString) {
  const char *haystack = "12345";
  const char *needle = "";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), haystack);
}

TEST(LlvmLibcStrStrTest, HaystackIsEmptyString) {
  const char *haystack = "";
  const char *needle = "12345";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), nullptr);
}

TEST(LlvmLibcStrStrTest, HaystackAndNeedleAreEmptyStrings) {
  const char *haystack = "";
  const char *needle = "";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), "");
}

TEST(LlvmLibcStrStrTest, HaystackAndNeedleAreSingleCharacters) {
  const char *haystack = "a";
  // Same characer returns that character.
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, /*needle=*/"a"), "a");
  // Different character returns nullptr.
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, /*needle=*/"b"), nullptr);
}

TEST(LlvmLibcStrStrTest, NeedleEqualToHaystack) {
  const char *haystack = "12345";
  const char *needle = "12345";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), "12345");
}

TEST(LlvmLibcStrStrTest, NeedleSmallerThanHaystack) {
  const char *haystack = "12345";
  const char *needle = "345";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), "345");
}

TEST(LlvmLibcStrStrTest, NeedleLargerThanHaystack) {
  const char *haystack = "123";
  const char *needle = "12345";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), nullptr);
}

TEST(LlvmLibcStrStrTest, NeedleAtBeginning) {
  const char *haystack = "12345";
  const char *needle = "12";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), "12345");
}

TEST(LlvmLibcStrStrTest, NeedleInMiddle) {
  const char *haystack = "abcdefghi";
  const char *needle = "def";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), "defghi");
}

TEST(LlvmLibcStrStrTest, NeedleDirectlyBeforeNullTerminator) {
  const char *haystack = "abcdefghi";
  const char *needle = "ghi";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), "ghi");
}

TEST(LlvmLibcStrStrTest, NeedlePastNullTerminator) {
  const char haystack[5] = {'1', '2', '\0', '3', '4'};
  // Shouldn't find anything after the null terminator.
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, /*needle=*/"3"), nullptr);
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, /*needle=*/"4"), nullptr);
}

TEST(LlvmLibcStrStrTest, PartialNeedle) {
  const char *haystack = "la_ap_lap";
  const char *needle = "lap";
  // Shouldn't find la or ap.
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), "lap");
}

TEST(LlvmLibcStrStrTest, MisspelledNeedle) {
  const char *haystack = "atalloftwocities...wait, tale";
  const char *needle = "tale";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), "tale");
}

TEST(LlvmLibcStrStrTest, AnagramNeedle) {
  const char *haystack = "dgo_ogd_god_odg_gdo_dog";
  const char *needle = "dog";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, needle), "dog");
}

TEST(LlvmLibcStrStrTest, MorphedNeedle) {
  // Changes a single letter in the needle to mismatch with the haystack.
  const char *haystack = "once upon a time";
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, "time"), "time");
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, "lime"), nullptr);
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, "tome"), nullptr);
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, "tire"), nullptr);
  ASSERT_STREQ(LIBC_NAMESPACE::strstr(haystack, "timo"), nullptr);
}

TEST(LlvmLibcStrStrTest, PeriodicAndOverlappingNeedles) {
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("bbababab", "ababab"), "ababab");
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("bbababacababab", "ababab"), "ababab");
  EXPECT_EQ(LIBC_NAMESPACE::strstr("bbababac", "ababab"), nullptr);
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("bbababababxyz", "ababab"),
               "ababababxyz");
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("xxabaaabaaab", "aaabaaab"), "aaabaaab");
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("xbabcababcab", "ababcab"), "ababcab");
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("xbabcababcabxyz", "ababcab"),
               "ababcabxyz");
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("xaaaabaaaa", "baaaa"), "baaaa");
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("aaaaaaaaab", "aaaab"), "aaaab");
  EXPECT_EQ(LIBC_NAMESPACE::strstr("aaaaaaaaaa", "aaaab"), nullptr);
}

TEST(LlvmLibcStrStrTest, SingleCharacterAtNonZeroOffset) {
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("abcdef", "d"), "def");
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("abcdef", "f"), "f");
  EXPECT_EQ(LIBC_NAMESPACE::strstr("abcdef", "z"), nullptr);
}

TEST(LlvmLibcStrStrTest, HighBitCharacters) {
  constexpr char haystack[] = "\x80\xff\x7f\x80\xff\x81";
  constexpr char needle[] = "\x80\xff\x81";
  EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(haystack, needle)),
            haystack + 3);
}

TEST(LlvmLibcStrStrTest, ShortNeedlesAndBoundaries) {
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("abacadae", "ae"), "ae");
  EXPECT_EQ(LIBC_NAMESPACE::strstr("abacadae", "af"), nullptr);
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("aaabaaacaaad", "aad"), "aad");
  EXPECT_EQ(LIBC_NAMESPACE::strstr("a", "ab"), nullptr);
  EXPECT_EQ(LIBC_NAMESPACE::strstr("ab", "abc"), nullptr);
  EXPECT_EQ(LIBC_NAMESPACE::strstr("abc", "abcd"), nullptr);
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("xxxx12345yyyy", "1234"), "12345yyyy");
  EXPECT_STREQ(LIBC_NAMESPACE::strstr("xxxx12345yyyy", "12345"), "12345yyyy");
  EXPECT_EQ(LIBC_NAMESPACE::strstr("xxxx12345yyyy", "12346"), nullptr);

  constexpr char d2[] = {'x', 'a', '\0', 'a', 'b', '\0'};
  EXPECT_EQ(LIBC_NAMESPACE::strstr(d2, "ab"), nullptr);
}

TEST(LlvmLibcStrStrTest, LazyChunkBoundariesAndRepetitiveInputs) {
  // Exercise NullTerminatedHaystack across initial (256), growth (1024), and
  // steady-state (2048) chunk boundaries as well as linear-time repetition.
  constexpr size_t HAYSTACK_LEN = 4096;
  static char haystack[HAYSTACK_LEN + 1];
  for (size_t i = 0; i < HAYSTACK_LEN; ++i)
    haystack[i] = 'a';
  haystack[HAYSTACK_LEN] = '\0';

  constexpr char needle[] = "aaaaab";
  EXPECT_EQ(LIBC_NAMESPACE::strstr(haystack, needle), nullptr);

  constexpr size_t OFFSETS[] = {0, 250, 256, 1020, 1024, 2048, 3500, 4090};
  for (size_t off : OFFSETS) {
    haystack[off + 5] = 'b';
    EXPECT_EQ(LIBC_NAMESPACE::strstr(haystack, needle), haystack + off);
    haystack[off + 5] = 'a';
  }

  // Left-half mismatch step and periodic/non-periodic transitions starting at
  // haystack[0] == needle[0].
  {
    constexpr char h1[] = "abbaabaa";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h1, "aabaa")),
              h1 + 3);
    EXPECT_EQ(LIBC_NAMESPACE::strstr("aaaaaa", "abaaa"), nullptr);
    constexpr char h2[] = "bbaaaa";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h2, "baaaa")),
              h2 + 1);
  }

  // NUL-boundary decoys that catch reading past '\0' even without sanitizers.
  {
    constexpr char d5[] = {'x', 'a', 'b', 'c', 'd', '\0',
                           'a', 'b', 'c', 'd', 'e', '\0'};
    EXPECT_EQ(LIBC_NAMESPACE::strstr(d5, "abcde"), nullptr);
    constexpr char d6[] = {'a', 'b', 'c', 'd', 'x', '\0',
                           'a', 'b', 'c', 'd', 'e', '\0'};
    EXPECT_EQ(LIBC_NAMESPACE::strstr(d6, "abcde"), nullptr);
  }

  // Needle longer than INITIAL_CHUNK_SIZE (256) so `need > base_chunk` runs.
  {
    constexpr size_t LONG_N = 300;
    static char long_needle[LONG_N + 1];
    static char long_haystack[2 * LONG_N + 1];
    long_needle[0] = 'b';
    for (size_t i = 1; i < LONG_N; ++i)
      long_needle[i] = 'a';
    long_needle[LONG_N] = '\0';

    long_haystack[0] = 'b';
    for (size_t i = 1; i < LONG_N; ++i)
      long_haystack[i] = 'a';
    long_haystack[271] = 'c';
    for (size_t i = 0; i < LONG_N; ++i)
      long_haystack[LONG_N + i] = long_needle[i];
    long_haystack[2 * LONG_N] = '\0';

    EXPECT_EQ(LIBC_NAMESPACE::strstr(long_haystack, long_needle),
              long_haystack + LONG_N);
  }

  // Exercise skip-table clamp, absent-pair single/inner jumps, and memory
  // resets through NullTerminatedHaystack as well.
  {
    constexpr char h1[] = "abbaaabaa";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h1, "aabaa")),
              h1 + 4);
    EXPECT_EQ(LIBC_NAMESPACE::strstr("abbaabbaa", "aabaa"), nullptr);
    constexpr char h2[] = "aaabaaaaa";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h2, "aaaaa")),
              h2 + 4);
    constexpr char h3[] = "baabaaaa";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h3, "baaaa")),
              h3 + 3);
    constexpr char h4[] = "bcccccccbaaaa";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h4, "baaaa")),
              h4 + 8);
    EXPECT_EQ(LIBC_NAMESPACE::strstr("acbaaccccbaa", "aabaa"), nullptr);
    constexpr char h5[] = "abbaabaaabaabaa";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h5, "aabaabaa")),
              h5 + 7);
    constexpr char h6[] = "azzabcde";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h6, "abcde")),
              h6 + 3);
    constexpr char h7[] = "azzzabcde";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h7, "abcde")),
              h7 + 4);
    constexpr char h8[] = "azzzzzzzabcde";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::strstr(h8, "abcde")),
              h8 + 8);
  }
}
