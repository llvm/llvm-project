//===-- Unittests for ctermid ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/stdio_macros.h"
#include "src/stdio/ctermid.h"
#include "test/UnitTest/Test.h"

TEST(LlvmLibcCtermidTest, ValidBufferGiven) {
  char s[L_ctermid];
  char *out = LIBC_NAMESPACE::ctermid(s);
  ASSERT_STREQ(out, "/dev/tty");
}

TEST(LlvmLibcCtermidTest, NullptrBufferGiven) {
  char *s = nullptr;
  char *out = LIBC_NAMESPACE::ctermid(s);
  ASSERT_STREQ(out, "/dev/tty");
}

TEST(LlvmLibcCtermidTest, FilledBufferGiven) {
  char s[L_ctermid];
  for (int i = 0; i < L_ctermid; i++) {
    s[i] = 'a';
  }
  char *out = LIBC_NAMESPACE::ctermid(s);
  ASSERT_EQ(out[L_ctermid - 1], '\0');
  ASSERT_STREQ(out, "/dev/tty");
}
