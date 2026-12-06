//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for memmem.
///
//===----------------------------------------------------------------------===//

#include "hdr/types/size_t.h"
#include "src/string/memmem.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcMemmemTest, EmptyHaystackEmptyNeedleReturnsHaystck) {
  char *h = nullptr;
  char *n = nullptr;
  void *result = LIBC_NAMESPACE::memmem(h, 0, n, 0);
  ASSERT_EQ(static_cast<char *>(result), h);
}

TEST(LlvmLibcMemmemTest, EmptyHaystackNonEmptyNeedleReturnsNull) {
  char *h = nullptr;
  char n[] = {'a', 'b', 'c'};
  void *result = LIBC_NAMESPACE::memmem(h, 0, n, sizeof(n));
  ASSERT_EQ(result, static_cast<void *>(nullptr));
}

TEST(LlvmLibcMemmemTest, EmptyNeedleReturnsHaystack) {
  char h[] = {'a', 'b', 'c'};
  char *n = nullptr;
  void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, 0);
  ASSERT_EQ(static_cast<char *>(result), h + 0);
}

TEST(LlvmLibcMemmemTest, ExactMatchReturnsHaystack) {
  char h[] = {'a', 'b', 'c'};
  char n[] = {'a', 'b', 'c'};
  void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
  ASSERT_EQ(static_cast<char *>(result), h + 0);
}

TEST(LlvmLibcMemmemTest, ReturnFirstMatchOfNeedle) {
  char h[] = {'a', 'a', 'b', 'c'};
  char n[] = {'a'};
  void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
  ASSERT_EQ(static_cast<char *>(result), h + 0);
}

TEST(LlvmLibcMemmemTest, ReturnFirstExactMatchOfNeedle) {
  {
    char h[] = {'a', 'b', 'a', 'c', 'a', 'a'};
    char n[] = {'a', 'a'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    ASSERT_EQ(static_cast<char *>(result), h + 4);
  }
  {
    char h[] = {'a', 'a', 'b', 'a', 'b', 'a'};
    char n[] = {'a', 'b', 'a'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    ASSERT_EQ(static_cast<char *>(result), h + 1);
  }
}

TEST(LlvmLibcMemmemTest, NullTerminatorDoesNotInterruptMatch) {
  char h[] = {'\0', 'a', 'b'};
  char n[] = {'a', 'b'};
  void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
  ASSERT_EQ(static_cast<char *>(result), h + 1);
}

TEST(LlvmLibcMemmemTest, ReturnNullIfNoExactMatch) {
  {
    char h[] = {'a'};
    char n[] = {'a', 'a'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    ASSERT_EQ(result, static_cast<void *>(nullptr));
  }
  {
    char h[] = {'a', 'A'};
    char n[] = {'a', 'a'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    ASSERT_EQ(result, static_cast<void *>(nullptr));
  }
  {
    char h[] = {'a'};
    char n[] = {'a', '\0'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    ASSERT_EQ(result, static_cast<void *>(nullptr));
  }
  {
    char h[] = {'\0'};
    char n[] = {'\0', '\0'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    ASSERT_EQ(result, static_cast<void *>(nullptr));
  }
}

TEST(LlvmLibcMemmemTest, ReturnMatchOfSpecifiedNeedleLength) {
  {
    char h[] = {'a', 'b', 'c'};
    char n[] = {'x', 'y', 'z'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, 0);
    ASSERT_EQ(static_cast<char *>(result), h + 0);
  }
  {
    char h[] = {'a', 'b', 'c'};
    char n[] = {'b', 'c', 'a'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, 2);
    ASSERT_EQ(static_cast<char *>(result), h + 1);
  }
}

TEST(LlvmLibcMemmemTest, ReturnNullIfInadequateHaystackLength) {
  {
    char h[] = {'a', 'b', 'c'};
    char n[] = {'c'};
    void *result = LIBC_NAMESPACE::memmem(h, 2, n, sizeof(n));
    ASSERT_EQ(result, static_cast<void *>(nullptr));
  }
  {
    char h[] = {'a', 'b', 'c'};
    char n[] = {'a', 'b', 'c'};
    void *result = LIBC_NAMESPACE::memmem(h, 2, n, sizeof(n));
    ASSERT_EQ(result, static_cast<void *>(nullptr));
  }
}

TEST(LlvmLibcMemmemTest, PeriodicNeedles) {
  {
    constexpr char h[] = "aaabaaaa";
    constexpr char n[] = "aaaa";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 4);
  }
  {
    constexpr char h[] = "bbababab";
    constexpr char n[] = "ababab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 2);
  }
  {
    constexpr char h[] = "xabaaabaa";
    constexpr char n[] = "aabaa";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 4);
  }
  {
    constexpr char h[] = "xxabaaabaaab";
    constexpr char n[] = "aaabaaab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 4);
  }
  {
    constexpr char h[] = "xxabaaabaaa";
    constexpr char n[] = "aaabaaa";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 4);
  }
  {
    constexpr char h[] = "aaabaaacaaabaaab";
    constexpr char n[] = "aaabaaab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 8);
  }
  {
    constexpr char h[] = "bbababacababab";
    constexpr char n[] = "ababab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 8);
  }
  {
    constexpr char h[] = "xxabaaabaaacaaabaaab";
    constexpr char n[] = "aaabaaab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 12);
  }
  {
    constexpr char h[] = "bbababac";
    constexpr char n[] = "ababab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(result, nullptr);
  }
  {
    constexpr char h[] = "xxabaaabaaac";
    constexpr char n[] = "aaabaaab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(result, nullptr);
  }
  {
    constexpr char h[] = "bbababababxyz";
    constexpr char n[] = "ababab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 2);
  }
}

TEST(LlvmLibcMemmemTest, NonPeriodicNeedles) {
  {
    constexpr char h[] = "xbabcababcab";
    constexpr char n[] = "ababcab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 5);
  }
  {
    constexpr char h[] = "xbabcababcabxyz";
    constexpr char n[] = "ababcab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 5);
  }
  {
    constexpr char h[] = "ababcac_ababcab";
    constexpr char n[] = "ababcab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 8);
  }
  {
    constexpr char h[] = "aaaaaaaaab";
    constexpr char n[] = "aaaab";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 5);
  }
  {
    constexpr char h[] = "xaaaabaaaa";
    constexpr char n[] = "baaaa";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 5);
  }
}

TEST(LlvmLibcMemmemTest, SingleByteNeedles) {
  {
    constexpr char h[] = "abcd";
    constexpr char n[] = "b";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 1);
  }
  {
    constexpr char h[] = "abcd";
    constexpr char n[] = "d";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(static_cast<const char *>(result), h + 3);
  }
  {
    constexpr char h[] = {'a', '\0', 'b', 'c'};
    constexpr char n[] = {'\0'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    EXPECT_EQ(static_cast<const char *>(result), h + 1);
  }
  {
    constexpr char h[] = "abcd";
    constexpr char n[] = "z";
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h) - 1, n, sizeof(n) - 1);
    EXPECT_EQ(result, nullptr);
  }
}

TEST(LlvmLibcMemmemTest, EmbeddedNullInNeedle) {
  {
    constexpr char h[] = {'x', 'a', '\0', 'a', '\0', 'a', '\0', 'a', 'y'};
    constexpr char n[] = {'\0', 'a', '\0', 'a'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    EXPECT_EQ(static_cast<const char *>(result), h + 2);
  }
  {
    constexpr char h[] = {'a', '\0', 'a', '\0', 'b', 'c'};
    constexpr char n[] = {'\0', 'a', '\0', 'b'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    EXPECT_EQ(static_cast<const char *>(result), h + 1);
  }
  {
    constexpr char h[] = {'a', '\0', 'a', '\0', 'a'};
    constexpr char n[] = {'\0', 'a', '\0', 'b'};
    void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
    EXPECT_EQ(result, nullptr);
  }
}

TEST(LlvmLibcMemmemTest, HighBitBytes) {
  constexpr unsigned char h[] = {0x80, 0xff, 0x00, 0x7f, 0x80, 0xff, 0x81};
  constexpr unsigned char n[] = {0x80, 0xff, 0x81};
  void *result = LIBC_NAMESPACE::memmem(h, sizeof(h), n, sizeof(n));
  EXPECT_EQ(static_cast<const unsigned char *>(result), h + 4);
}

TEST(LlvmLibcMemmemTest, RepetitiveLongInputs) {
  constexpr size_t HAYSTACK_LEN = 4096;
  constexpr size_t NEEDLE_LEN = 2048;
  static char haystack[HAYSTACK_LEN];
  static char needle[NEEDLE_LEN];

  for (size_t i = 0; i < HAYSTACK_LEN; ++i)
    haystack[i] = 'a';
  for (size_t i = 0; i < NEEDLE_LEN; ++i)
    needle[i] = 'a';

  needle[NEEDLE_LEN - 1] = 'b';
  EXPECT_EQ(LIBC_NAMESPACE::memmem(haystack, HAYSTACK_LEN, needle, NEEDLE_LEN),
            nullptr);

  haystack[HAYSTACK_LEN - 1] = 'b';
  EXPECT_EQ(static_cast<char *>(LIBC_NAMESPACE::memmem(haystack, HAYSTACK_LEN,
                                                       needle, NEEDLE_LEN)),
            haystack + (HAYSTACK_LEN - NEEDLE_LEN));

  haystack[HAYSTACK_LEN - 1] = 'a';
  needle[NEEDLE_LEN - 1] = 'a';
  needle[0] = 'b';
  EXPECT_EQ(LIBC_NAMESPACE::memmem(haystack, HAYSTACK_LEN, needle, NEEDLE_LEN),
            nullptr);

  haystack[HAYSTACK_LEN - NEEDLE_LEN] = 'b';
  EXPECT_EQ(static_cast<char *>(LIBC_NAMESPACE::memmem(haystack, HAYSTACK_LEN,
                                                       needle, NEEDLE_LEN)),
            haystack + (HAYSTACK_LEN - NEEDLE_LEN));
}

TEST(LlvmLibcMemmemTest, ShortNeedleFastPaths) {
  // 2-, 3-, and 4-byte needles at start, middle, end, and absent.
  {
    constexpr char h[] = "abacadae";
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::memmem(h, 8, "ab", 2)),
              h);
    EXPECT_EQ(static_cast<const char *>(LIBC_NAMESPACE::memmem(h, 8, "ae", 2)),
              h + 6);
    EXPECT_EQ(LIBC_NAMESPACE::memmem(h, 8, "af", 2), nullptr);
  }
  {
    constexpr char h[] = "aaabaaacaaad";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h, 12, "aad", 3)),
        h + 9);
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h, 12, "aac", 3)),
        h + 5);
    EXPECT_EQ(LIBC_NAMESPACE::memmem(h, 12, "aae", 3), nullptr);
  }
  {
    constexpr char h[] = "aaaaaaaab";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h, 9, "aaab", 4)),
        h + 5);
    EXPECT_EQ(LIBC_NAMESPACE::memmem(h, 9, "aaac", 4), nullptr);
  }
  // Length 4 vs length 5 boundary (short-needle fast path vs Two-Way).
  {
    constexpr char h[] = "xxxx12345yyyy";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h, 13, "1234", 4)),
        h + 4);
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h, 13, "12345", 5)),
        h + 4);
    EXPECT_EQ(LIBC_NAMESPACE::memmem(h, 13, "12346", 5), nullptr);
  }
  // Short needles containing embedded NUL bytes.
  {
    constexpr char h[] = {'\0', 'a', '\0', 'b', '\0', 'a', '\0', 'c'};
    constexpr char n4[] = {'\0', 'a', '\0', 'c'};
    EXPECT_EQ(static_cast<const char *>(
                  LIBC_NAMESPACE::memmem(h, sizeof(h), n4, sizeof(n4))),
              h + 4);
  }
  // Exact boundary check (`h >= end`) and 5-byte middle-byte check (`<= 4`).
  {
    constexpr char h[] = "aaba";
    EXPECT_EQ(LIBC_NAMESPACE::memmem(h, 3, "aba", 3), nullptr);
    EXPECT_EQ(LIBC_NAMESPACE::memmem("aabaa", 5, "aaaaa", 5), nullptr);
  }
  // Left-half mismatch step and periodic/non-periodic Two-Way transitions
  // starting at haystack[0] == needle[0] so the first-byte prefilter enters
  // two_way_search directly.
  {
    constexpr char h1[] = "abbaabaa";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h1, 8, "aabaa", 5)),
        h1 + 3);
    EXPECT_EQ(LIBC_NAMESPACE::memmem("aaaaaa", 6, "abaaa", 5), nullptr);
    constexpr char h2[] = "bbaaaa";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h2, 6, "baaaa", 5)),
        h2 + 1);
  }
}

TEST(LlvmLibcMemmemTest, SkipTableWindowAndPeriodicInteractions) {
  // Exercise needles longer than the 255-byte skip-table window clamp. Set
  // haystack[0] == needle[0] so the first-byte prefilter enters two_way_search
  // and runs both the absent-pair inner loop and the 255-byte window clamp.
  {
    constexpr size_t NEEDLE_LEN = 300;
    constexpr size_t HAYSTACK_LEN = 1200;
    static char needle[NEEDLE_LEN];
    static char haystack[HAYSTACK_LEN];

    for (size_t i = 0; i < NEEDLE_LEN; ++i)
      needle[i] = static_cast<char>('a' + (i % 13));
    for (size_t i = 0; i < HAYSTACK_LEN; ++i)
      haystack[i] = 'z';
    haystack[0] = needle[0];

    EXPECT_EQ(
        LIBC_NAMESPACE::memmem(haystack, HAYSTACK_LEN, needle, NEEDLE_LEN),
        nullptr);

    constexpr size_t MATCH_POS = 700;
    for (size_t i = 0; i < NEEDLE_LEN; ++i)
      haystack[MATCH_POS + i] = needle[i];
    EXPECT_EQ(static_cast<char *>(LIBC_NAMESPACE::memmem(haystack, HAYSTACK_LEN,
                                                         needle, NEEDLE_LEN)),
              haystack + MATCH_POS);
  }

  // Exact 255-byte window boundary: a pair at offset 255 from the needle end
  // must stay representable without overflowing uint8_t (`1 + 255 == 256`).
  {
    constexpr size_t NEEDLE_LEN = 300;
    constexpr size_t MATCH_POS = 255;
    constexpr size_t HAYSTACK_LEN = MATCH_POS + NEEDLE_LEN;
    static char needle[NEEDLE_LEN];
    static char haystack[HAYSTACK_LEN];

    for (size_t i = 0; i < NEEDLE_LEN; ++i)
      needle[i] = 'a';
    needle[43] = 'x';
    needle[44] = 'y';

    haystack[0] = 'a';
    for (size_t i = 1; i < MATCH_POS; ++i)
      haystack[i] = 'z';
    for (size_t i = 0; i < NEEDLE_LEN; ++i)
      haystack[MATCH_POS + i] = needle[i];

    EXPECT_EQ(static_cast<char *>(LIBC_NAMESPACE::memmem(haystack, HAYSTACK_LEN,
                                                         needle, NEEDLE_LEN)),
              haystack + MATCH_POS);
  }

  // Exercise the `memory > 0` skip clamp (`mem0 - 1` tight bound), memory
  // reset after skip and absent-pair jumps, window first-pair entry, absent-
  // pair single/multi-step jumps, and exact `max_pos` upper bound.
  {
    constexpr char h1[] = "abbaaabaa";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h1, 9, "aabaa", 5)),
        h1 + 4);
    EXPECT_EQ(LIBC_NAMESPACE::memmem("abbaabbaa", 9, "aabaa", 5), nullptr);
    constexpr char h2[] = "aaabaaaaa";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h2, 9, "aaaaa", 5)),
        h2 + 4);
    EXPECT_EQ(LIBC_NAMESPACE::memmem(h2, 8, "aaaaa", 5), nullptr);
    constexpr char h3[] = "baabaaaa";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h3, 8, "baaaa", 5)),
        h3 + 3);
    constexpr char h4[] = "bcccccccbaaaa";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h4, 13, "baaaa", 5)),
        h4 + 8);
    EXPECT_EQ(LIBC_NAMESPACE::memmem("acbaaccccbaa", 12, "aabaa", 5), nullptr);
    constexpr char h5[] = "abbaabaaabaabaa";
    EXPECT_EQ(static_cast<const char *>(
                  LIBC_NAMESPACE::memmem(h5, 15, "aabaabaa", 8)),
              h5 + 7);
    constexpr char h6[] = "azzabcde";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h6, 8, "abcde", 5)),
        h6 + 3);
    constexpr char h7[] = "azzzabcde";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h7, 9, "abcde", 5)),
        h7 + 4);
    constexpr char h8[] = "azzzzzzzabcde";
    EXPECT_EQ(
        static_cast<const char *>(LIBC_NAMESPACE::memmem(h8, 13, "abcde", 5)),
        h8 + 8);
  }
}
