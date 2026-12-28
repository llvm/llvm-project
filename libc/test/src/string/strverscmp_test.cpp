//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for strverscmp.
///
//===----------------------------------------------------------------------===//

#include "src/string/strverscmp.h"
#include "test/UnitTest/Test.h"

#include <stddef.h>

TEST(LlvmLibcStrVersCmpTest, EqualStrings) {
  const char *same = "v1.02.30";
  ASSERT_EQ(LIBC_NAMESPACE::strverscmp(same, same), 0);
  ASSERT_EQ(LIBC_NAMESPACE::strverscmp("", ""), 0);
  ASSERT_EQ(LIBC_NAMESPACE::strverscmp("abc", "abc"), 0);
  ASSERT_EQ(LIBC_NAMESPACE::strverscmp("a1.2.3", "a1.2.3"), 0);
  ASSERT_EQ(LIBC_NAMESPACE::strverscmp("007", "007"), 0);
}

TEST(LlvmLibcStrVersCmpTest, NonDigitsCompareAsBytes) {
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("abc", "abd"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("abd", "abc"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("ab", "abc"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("abc", "ab"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("a", "1"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1", "a"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("\xff", "a"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("\x80", "\xff"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("/", "0"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp(":", "9"), 0);
}

TEST(LlvmLibcStrVersCmpTest, IntegralParts) {
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("9", "10"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("10", "9"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1.9", "1.10"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("item2", "item10"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("123", "124"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("1000", "999"), 0);
  // A number that ends first is smaller.
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1a", "10"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("10", "1a"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1", "10"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("12", "120"), 0);
  // Equal-length numbers are followed by the rest of the strings.
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("12a", "12b"), 0);
  // Boundary non-digits and high-bit bytes after an integral prefix.
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1/", "10"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1:", "10"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1\xff", "10"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("10", "1\xff"), 0);
  // Numbers wider than 64 bits must compare without overflow.
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("100000000000000000000000000000",
                                       "99999999999999999999999999999"),
            0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("99999999999999999999999999999",
                                       "100000000000000000000000000000"),
            0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("123456789012345678901234567890",
                                       "123456789012345678901234567891"),
            0);
}

TEST(LlvmLibcStrVersCmpTest, FractionalParts) {
  // Leading zeros make a fractional part that compares as bytes.
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("010", "09"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("01", "010"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("011", "01"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("001", "01"), 0);
  // Non-digits after a fractional prefix compare as bytes.
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("010", "01."), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("010", "01a"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("010", "01\xff"), 0);
  // A fractional part is smaller than an integral part.
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("09", "1"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("05", "10"), 0);
}

TEST(LlvmLibcStrVersCmpTest, LeadingZeros) {
  // After only zeros, more digits sort first.
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("000", "00"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("00", "000"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("00", "0"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("01", "0"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("09", "0"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("00", "0a"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("00", "0."), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("00", "0/"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("00", "0:"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("00", "0\xff"), 0);
  ASSERT_GT(LIBC_NAMESPACE::strverscmp("0\xff", "00"), 0);
}

// This is the example ordering from the GNU documentation of strverscmp.
TEST(LlvmLibcStrVersCmpTest, DocumentedOrder) {
  const char *const ORDER[] = {"000", "00", "01", "010", "09",
                               "0",   "1",  "9",  "10"};
  constexpr size_t N = sizeof(ORDER) / sizeof(ORDER[0]);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      int result = LIBC_NAMESPACE::strverscmp(ORDER[i], ORDER[j]);
      if (i < j)
        EXPECT_LT(result, 0);
      else if (i > j)
        EXPECT_GT(result, 0);
      else
        EXPECT_EQ(result, 0);
    }
  }
}

TEST(LlvmLibcStrVersCmpTest, VersionStrings) {
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("libfoo.so.1.2", "libfoo.so.1.10"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("foo-2.9.tar", "foo-2.10.tar"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1.0", "1.0.1"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1.01", "1.1"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("1.00.9", "1.00.10"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("01.9", "01.10"), 0);
  ASSERT_LT(LIBC_NAMESPACE::strverscmp("10.000", "10.00"), 0);
}

#if defined(LIBC_ADD_NULL_CHECKS)
TEST(LlvmLibcStrVersCmpTest, CrashOnNullPtr) {
  ASSERT_DEATH([]() { LIBC_NAMESPACE::strverscmp(nullptr, "a"); },
               WITH_SIGNAL(-1));
  ASSERT_DEATH([]() { LIBC_NAMESPACE::strverscmp("a", nullptr); },
               WITH_SIGNAL(-1));
  ASSERT_DEATH([]() { LIBC_NAMESPACE::strverscmp(nullptr, nullptr); },
               WITH_SIGNAL(-1));
}
#endif // defined(LIBC_ADD_NULL_CHECKS)
