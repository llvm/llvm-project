//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for strndup.
///
//===----------------------------------------------------------------------===//

#include "src/__support/macros/properties/os.h"
#include "src/string/strndup.h"
#include "test/UnitTest/Test.h"

#if !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)
#include "memory_utils/protected_pages.h"
#endif // !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)

TEST(LlvmLibcstrndupTest, EmptyString) {
  const char *empty = "";

  char *result = LIBC_NAMESPACE::strndup(empty, 1);
  ASSERT_NE(result, static_cast<char *>(nullptr));
  ASSERT_NE(empty, const_cast<const char *>(result));
  ASSERT_STREQ(empty, result);
  ::free(result);
}

TEST(LlvmLibcstrndupTest, AnyString) {
  const char *abc = "abc";

  char *result = LIBC_NAMESPACE::strndup(abc, 3);

  ASSERT_NE(result, static_cast<char *>(nullptr));
  ASSERT_NE(abc, const_cast<const char *>(result));
  ASSERT_STREQ(abc, result);
  ::free(result);

  result = LIBC_NAMESPACE::strndup(abc, 1);

  ASSERT_NE(result, static_cast<char *>(nullptr));
  ASSERT_NE(abc, const_cast<const char *>(result));
  ASSERT_STREQ("a", result);
  ::free(result);

  result = LIBC_NAMESPACE::strndup(abc, 10);

  ASSERT_NE(result, static_cast<char *>(nullptr));
  ASSERT_NE(abc, const_cast<const char *>(result));
  ASSERT_STREQ(abc, result);
  ::free(result);
}

TEST(LlvmLibcstrndupTest, NullPtr) {
  char *result = LIBC_NAMESPACE::strndup(nullptr, 0);

  ASSERT_EQ(result, static_cast<char *>(nullptr));
}

TEST(LlvmLibcstrndupTest, UnterminatedString) {
  constexpr char SRC[4] = {'a', 'b', 'c', 'd'};

  char *result = LIBC_NAMESPACE::strndup(SRC, 2);
  ASSERT_NE(result, static_cast<char *>(nullptr));
  EXPECT_STREQ(result, "ab");
  ::free(result);

  result = LIBC_NAMESPACE::strndup(SRC, 4);
  ASSERT_NE(result, static_cast<char *>(nullptr));
  EXPECT_STREQ(result, "abcd");
  ::free(result);

  result = LIBC_NAMESPACE::strndup(SRC, 0);
  ASSERT_NE(result, static_cast<char *>(nullptr));
  EXPECT_STREQ(result, "");
  ::free(result);

  constexpr char LONG_SRC[36] = {'0', '1', '2', '3', '4', '5', '6', '7', '8',
                                 '9', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
                                 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q',
                                 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'};
  result = LIBC_NAMESPACE::strndup(LONG_SRC, sizeof(LONG_SRC));
  ASSERT_NE(result, static_cast<char *>(nullptr));
  EXPECT_STREQ(result, "0123456789abcdefghijklmnopqrstuvwxyz");
  ::free(result);

  result = LIBC_NAMESPACE::strndup(LONG_SRC, 16);
  ASSERT_NE(result, static_cast<char *>(nullptr));
  EXPECT_STREQ(result, "0123456789abcdef");
  ::free(result);
}

#if !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)
TEST(LlvmLibcstrndupTest, CheckAccess) {
  ProtectedPages pages;
  Page page = pages.GetPageA().WithAccess(PROT_READ | PROT_WRITE);

  char *short_buf = reinterpret_cast<char *>(page.top(4));
  short_buf[0] = 'a';
  short_buf[1] = 'b';
  short_buf[2] = 'c';
  short_buf[3] = 'd';

  char *result = LIBC_NAMESPACE::strndup(short_buf, 2);
  ASSERT_NE(result, static_cast<char *>(nullptr));
  EXPECT_STREQ(result, "ab");
  ::free(result);

  result = LIBC_NAMESPACE::strndup(short_buf, 4);
  ASSERT_NE(result, static_cast<char *>(nullptr));
  EXPECT_STREQ(result, "abcd");
  ::free(result);

  result = LIBC_NAMESPACE::strndup(reinterpret_cast<char *>(page.top(0)), 0);
  ASSERT_NE(result, static_cast<char *>(nullptr));
  EXPECT_STREQ(result, "");
  ::free(result);

  constexpr char ALNUM[36] = {'0', '1', '2', '3', '4', '5', '6', '7', '8',
                              '9', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
                              'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q',
                              'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'};
  char *long_buf = reinterpret_cast<char *>(page.top(sizeof(ALNUM)));
  for (size_t i = 0; i < sizeof(ALNUM); ++i)
    long_buf[i] = ALNUM[i];

  result = LIBC_NAMESPACE::strndup(long_buf, sizeof(ALNUM));
  ASSERT_NE(result, static_cast<char *>(nullptr));
  EXPECT_STREQ(result, "0123456789abcdefghijklmnopqrstuvwxyz");
  ::free(result);
}
#endif // !defined(LIBC_FULL_BUILD) && defined(LIBC_TARGET_OS_IS_LINUX)
