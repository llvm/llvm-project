//===-- Unittests for the scanf String Reader -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/string_view.h"
#include "src/stdio/scanf_core/string_reader.h"

#include "test/UnitTest/Test.h"

TEST(LlvmLibcScanfStringReaderTest, Constructor) {
  char str[10];
  // buff_len justneeds to be a big number. The specific value isn't important
  // in the real world.
  LIBC_NAMESPACE::scanf_core::StringReader reader(const_cast<char *>(str),
                                                  1000000);
}

TEST(LlvmLibcScanfStringReaderTest, SimpleRead) {
  const char *str = "abc";
  LIBC_NAMESPACE::scanf_core::StringReader reader(const_cast<char *>(str),
                                                  1000000);

  for (size_t i = 0; i < sizeof("abc"); ++i) {
    ASSERT_EQ(str[i], reader.getc());
  }
}

TEST(LlvmLibcScanfStringReaderTest, ReadAndReverse) {
  const char *str = "abcDEF123";
  LIBC_NAMESPACE::scanf_core::StringReader reader(const_cast<char *>(str),
                                                  1000000);

  for (size_t i = 0; i < 5; ++i) {
    ASSERT_EQ(str[i], reader.getc());
  }

  // Move back by 3, cursor should now be on 2
  reader.ungetc(str[4]);
  reader.ungetc(str[3]);
  reader.ungetc(str[2]);

  for (size_t i = 2; i < 7; ++i) {
    ASSERT_EQ(str[i], reader.getc());
  }

  // Move back by 2, cursor should now be on 5
  reader.ungetc(str[6]);
  reader.ungetc(str[5]);

  for (size_t i = 5; i < 9; ++i) {
    ASSERT_EQ(str[i], reader.getc());
  }

  // Move back by 9, which should be back to the start.
  for (size_t i = 0; i < 9; ++i) {
    reader.ungetc(str[8 - i]);
  }

  // Check the whole string.
  for (size_t i = 0; i < sizeof("abcDEF123"); ++i) {
    ASSERT_EQ(str[i], reader.getc());
  }
}

TEST(LlvmLibcScanfStringReaderTest, EndOfInput) {
  const char str[] = "a\0b";
  LIBC_NAMESPACE::scanf_core::StringReader reader(str, sizeof(str));
  reader.ungetc('a');
  EXPECT_EQ(reader.chars_read(), size_t(0));
  EXPECT_EQ(reader.getc(), 'a');
  EXPECT_EQ(reader.getc(), '\0');
  EXPECT_EQ(reader.getc(), '\0');
  reader.ungetc('\0');
  EXPECT_TRUE(reader.reached_input_end());
  EXPECT_EQ(reader.chars_read(), size_t(1));
}
