//===-- Unittests for strcmp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/__support/macros/properties/os.h" // LIBC_TARGET_OS_IS_LINUX
#include "src/string/strcmp.h"
#include "test/UnitTest/Test.h"

#include <stddef.h>

#if !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)
#include "memory_utils/protected_pages.h"
#endif // !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)

TEST(LlvmLibcStrCmpTest, EmptyStringsShouldReturnZero) {
  const char *s1 = "";
  const char *s2 = "";
  int result = LIBC_NAMESPACE::strcmp(s1, s2);
  ASSERT_EQ(result, 0);

  // Verify operands reversed.
  result = LIBC_NAMESPACE::strcmp(s2, s1);
  ASSERT_EQ(result, 0);
}

TEST(LlvmLibcStrCmpTest, EmptyStringShouldNotEqualNonEmptyString) {
  const char *empty = "";
  const char *s2 = "abc";
  int result = LIBC_NAMESPACE::strcmp(empty, s2);
  ASSERT_LT(result, 0);

  // Similar case if empty string is second argument.
  const char *s3 = "123";
  result = LIBC_NAMESPACE::strcmp(s3, empty);
  ASSERT_GT(result, 0);
}

TEST(LlvmLibcStrCmpTest, EqualStringsShouldReturnZero) {
  const char *s1 = "abc";
  const char *s2 = "abc";
  int result = LIBC_NAMESPACE::strcmp(s1, s2);
  ASSERT_EQ(result, 0);

  // Verify operands reversed.
  result = LIBC_NAMESPACE::strcmp(s2, s1);
  ASSERT_EQ(result, 0);
}

TEST(LlvmLibcStrCmpTest, ShouldReturnResultOfFirstDifference) {
  const char *s1 = "___B42__";
  const char *s2 = "___C55__";
  int result = LIBC_NAMESPACE::strcmp(s1, s2);
  ASSERT_LT(result, 0);

  // Verify operands reversed.
  result = LIBC_NAMESPACE::strcmp(s2, s1);
  ASSERT_GT(result, 0);
}

TEST(LlvmLibcStrCmpTest, CapitalizedLetterShouldNotBeEqual) {
  const char *s1 = "abcd";
  const char *s2 = "abCd";
  int result = LIBC_NAMESPACE::strcmp(s1, s2);
  ASSERT_GT(result, 0);

  // Verify operands reversed.
  result = LIBC_NAMESPACE::strcmp(s2, s1);
  ASSERT_LT(result, 0);
}

TEST(LlvmLibcStrCmpTest, UnequalLengthStringsShouldNotReturnZero) {
  const char *s1 = "abc";
  const char *s2 = "abcd";
  int result = LIBC_NAMESPACE::strcmp(s1, s2);
  ASSERT_LT(result, 0);

  // Verify operands reversed.
  result = LIBC_NAMESPACE::strcmp(s2, s1);
  ASSERT_GT(result, 0);
}

TEST(LlvmLibcStrCmpTest, StringArgumentSwapChangesSign) {
  const char *a = "a";
  const char *b = "b";
  int result = LIBC_NAMESPACE::strcmp(b, a);
  ASSERT_GT(result, 0);

  result = LIBC_NAMESPACE::strcmp(a, b);
  ASSERT_LT(result, 0);
}

TEST(LlvmLibcStrCmpTest, Case) {
  const char *s1 = "aB";
  const char *s2 = "ab";
  int result = LIBC_NAMESPACE::strcmp(s1, s2);
  ASSERT_LT(result, 0);

  // Verify operands reversed.
  result = LIBC_NAMESPACE::strcmp(s2, s1);
  ASSERT_GT(result, 0);
}

TEST(LlvmLibcStrCmpTest, CharactersGreaterThan127ShouldBePositive) {
  const char s1[] = {static_cast<char>(128), '\0'};
  const char s2[] = {'\0'};
  int result = LIBC_NAMESPACE::strcmp(s1, s2);
  ASSERT_GT(result, 0);
}

TEST(LlvmLibcStrCmpTest, LongAndUnalignedStrings) {
  // Exercise multi-vector block loop and unaligned/tail paths, including
  // strings terminating right before sanitizer stack redzones.
  alignas(64) char buf1[200];
  alignas(64) char buf2[200];
  for (size_t len = 0; len < sizeof(buf1); ++len) {
    for (size_t i = 0; i < len; ++i) {
      buf1[i] = static_cast<char>('a' + (i % 26));
      buf2[i] = buf1[i];
    }
    buf1[len] = '\0';
    buf2[len] = '\0';
    ASSERT_EQ(LIBC_NAMESPACE::strcmp(buf1, buf2), 0);
    if (len > 0) {
      char orig = buf2[len - 1];
      buf2[len - 1] = (orig == 'z') ? 'a' : 'z';
      if (orig < buf2[len - 1]) {
        ASSERT_LT(LIBC_NAMESPACE::strcmp(buf1, buf2), 0);
        ASSERT_GT(LIBC_NAMESPACE::strcmp(buf2, buf1), 0);
      } else {
        ASSERT_GT(LIBC_NAMESPACE::strcmp(buf1, buf2), 0);
        ASSERT_LT(LIBC_NAMESPACE::strcmp(buf2, buf1), 0);
      }
      buf2[len - 1] = orig;
    }
  }

  // Misaligned starts terminating at the last byte of the stack buffers
  // (immediately before the sanitizer redzone).
  for (size_t off = 0; off < 16; ++off) {
    ASSERT_EQ(LIBC_NAMESPACE::strcmp(buf1 + off, buf2 + off), 0);
    buf2[sizeof(buf2) - 2] = 'Z';
    ASSERT_GT(LIBC_NAMESPACE::strcmp(buf1 + off, buf2 + off), 0);
    ASSERT_LT(LIBC_NAMESPACE::strcmp(buf2 + off, buf1 + off), 0);
    buf2[sizeof(buf2) - 2] = buf1[sizeof(buf1) - 2];
  }
}

#if !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)

TEST(LlvmLibcStrCmpTest, CheckPageBoundaryAccess) {
  ProtectedPages pages;
  const Page page_a = pages.GetPageA().WithAccess(PROT_READ | PROT_WRITE);
  const Page page_b = pages.GetPageB().WithAccess(PROT_READ | PROT_WRITE);

  // Flush both strings against trailing PROT_NONE guard pages (lengths 0..160).
  for (size_t len = 0; len <= 160; ++len) {
    char *a = reinterpret_cast<char *>(page_a.top(len + 1));
    char *b = reinterpret_cast<char *>(page_b.top(len + 1));
    for (size_t i = 0; i < len; ++i) {
      char c = static_cast<char>('a' + (i % 25));
      a[i] = c;
      b[i] = c;
    }
    a[len] = '\0';
    b[len] = '\0';
    ASSERT_EQ(LIBC_NAMESPACE::strcmp(a, b), 0);

    if (len > 0) {
      const size_t diff_positions[] = {0, len / 2, len - 1};
      for (size_t pos : diff_positions) {
        const char orig = a[pos];
        b[pos] = static_cast<char>(orig + 1);
        ASSERT_LT(LIBC_NAMESPACE::strcmp(a, b), 0);
        ASSERT_GT(LIBC_NAMESPACE::strcmp(b, a), 0);

        // Verify unsigned char ordering (0x80 > 0x7f) near the guard page.
        a[pos] = static_cast<char>(0x80);
        b[pos] = static_cast<char>(0x7f);
        ASSERT_GT(LIBC_NAMESPACE::strcmp(a, b), 0);
        ASSERT_LT(LIBC_NAMESPACE::strcmp(b, a), 0);

        a[pos] = orig;
        b[pos] = orig;
      }
    }
  }

  // Asymmetric pairs where one pointer starts at the leading guard page edge
  // (offset 0) and the other finishes flush against the trailing guard page.
  const size_t rems[] = {1,  2,  7,  15, 16, 17,  31,  32,
                         33, 63, 64, 65, 96, 127, 128, 129};
  for (size_t rem : rems) {
    const size_t len = rem - 1;
    char *near_end = reinterpret_cast<char *>(page_a.top(rem));
    char *at_start = reinterpret_cast<char *>(page_b.bottom(rem));
    for (size_t i = 0; i < len; ++i) {
      near_end[i] = 'x';
      at_start[i] = 'x';
    }
    near_end[len] = '\0';
    at_start[len] = '\0';
    ASSERT_EQ(LIBC_NAMESPACE::strcmp(near_end, at_start), 0);
    ASSERT_EQ(LIBC_NAMESPACE::strcmp(at_start, near_end), 0);

    // Shorter prefix at near_end vs longer string at at_start.
    at_start[len] = 'x';
    at_start[len + 1] = '\0';
    ASSERT_LT(LIBC_NAMESPACE::strcmp(near_end, at_start), 0);
    ASSERT_GT(LIBC_NAMESPACE::strcmp(at_start, near_end), 0);
  }

  // Page-offset pairs whose bitwise OR exceeds 4096 - VEC_SIZE (e.g.
  // 0xAA0 | 0x555 = 0xFF5) while both pointers remain well inside their pages.
  ASSERT_GE(page_a.page_size, static_cast<size_t>(4096));
  const size_t offset_pairs[][2] = {
      {0xAA0, 0x555}, {0xA80, 0x57F}, {0xAA0, 0x540}};
  const size_t test_lens[] = {0,  1,  7,  15, 16, 17,  31,  32, 33,
                              48, 63, 64, 65, 96, 127, 128, 160};
  for (const auto &pair : offset_pairs) {
    char *a = reinterpret_cast<char *>(page_a.page_ptr + pair[0]);
    char *b = reinterpret_cast<char *>(page_b.page_ptr + pair[1]);
    for (size_t len : test_lens) {
      for (size_t i = 0; i < len; ++i) {
        char c = static_cast<char>('a' + (i % 25));
        a[i] = c;
        b[i] = c;
      }
      a[len] = '\0';
      b[len] = '\0';
      ASSERT_EQ(LIBC_NAMESPACE::strcmp(a, b), 0);
      ASSERT_EQ(LIBC_NAMESPACE::strcmp(b, a), 0);
      if (len > 0) {
        const size_t pos = len - 1;
        b[pos] = static_cast<char>(a[pos] + 1);
        ASSERT_LT(LIBC_NAMESPACE::strcmp(a, b), 0);
        ASSERT_GT(LIBC_NAMESPACE::strcmp(b, a), 0);
      }
    }
  }
}

TEST(LlvmLibcStrCmpTest, CrossPageBoundary) {
  // Two adjacent readable pages bookended by PROT_NONE guard pages so strings
  // starting near the first page end cross directly into the second page.
  const size_t page_size = GetPageSize();
  const size_t map_len = 4 * page_size;
  auto alloc_two_pages = [&]() -> char * {
    void *mem =
        mmap(nullptr, map_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED)
      __builtin_trap();
    char *rw = static_cast<char *>(mem) + page_size;
    if (mprotect(rw, 2 * page_size, PROT_READ | PROT_WRITE) != 0)
      __builtin_trap();
    return rw;
  };

  char *buf_a = alloc_two_pages();
  char *buf_b = alloc_two_pages();

  const size_t dists[] = {1, 3, 5, 15, 16, 17, 31, 32, 33, 64, 65};
  const size_t max_len = 200;
  for (size_t da : dists) {
    for (size_t db : dists) {
      char *a = buf_a + page_size - da;
      char *b = buf_b + page_size - db;
      for (size_t i = 0; i < max_len; ++i) {
        char c = static_cast<char>('a' + (i % 25));
        a[i] = c;
        b[i] = c;
      }
      a[max_len] = '\0';
      b[max_len] = '\0';
      ASSERT_EQ(LIBC_NAMESPACE::strcmp(a, b), 0);

      const size_t min_d = da < db ? da : db;
      const size_t max_d = da > db ? da : db;
      const size_t diff_positions[] = {0,         min_d - 1, min_d,
                                       max_d - 1, max_d,     max_len - 1};
      for (size_t pos : diff_positions) {
        const char orig = b[pos];
        b[pos] = static_cast<char>(orig + 1);
        ASSERT_LT(LIBC_NAMESPACE::strcmp(a, b), 0);
        ASSERT_GT(LIBC_NAMESPACE::strcmp(b, a), 0);
        b[pos] = orig;
      }
    }
  }

  munmap(buf_a - page_size, map_len);
  munmap(buf_b - page_size, map_len);
}

#endif // !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)
