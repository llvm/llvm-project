//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/types/off64_t.h"
#include "src/fcntl/splice.h"
#include "src/unistd/close.h"
#include "src/unistd/pipe.h"
#include "src/unistd/read.h"
#include "src/unistd/write.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcFcntlSpliceTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcFcntlSpliceTest, PipeToPipeSplice) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

  int in_pipe[2];
  int out_pipe[2];
  ASSERT_THAT(LIBC_NAMESPACE::pipe(in_pipe), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::pipe(out_pipe), Succeeds(0));

  constexpr char DATA[] = "hello splice";
  constexpr size_t DATA_LEN = sizeof(DATA) - 1;
  ASSERT_THAT(LIBC_NAMESPACE::write(in_pipe[1], DATA, DATA_LEN),
              Succeeds(static_cast<ssize_t>(DATA_LEN)));

  ASSERT_THAT(LIBC_NAMESPACE::splice(in_pipe[0], nullptr, out_pipe[1], nullptr,
                                     DATA_LEN, 0),
              Succeeds(static_cast<ssize_t>(DATA_LEN)));

  char buf[DATA_LEN + 1] = {};
  ASSERT_THAT(LIBC_NAMESPACE::read(out_pipe[0], buf, DATA_LEN),
              Succeeds(static_cast<ssize_t>(DATA_LEN)));
  EXPECT_STREQ(buf, DATA);

  ASSERT_THAT(LIBC_NAMESPACE::close(in_pipe[0]), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::close(in_pipe[1]), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::close(out_pipe[0]), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::close(out_pipe[1]), Succeeds(0));
}

TEST_F(LlvmLibcFcntlSpliceTest, InvalidFdFails) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;

  ASSERT_THAT(LIBC_NAMESPACE::splice(-1, nullptr, -1, nullptr, 16, 0),
              Fails(EBADF, ssize_t(-1)));
}
