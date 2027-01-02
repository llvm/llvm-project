//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "src/__support/libc_errno.h"
#include "src/fcntl/open.h"
#include "src/sched/setns.h"
#include "src/unistd/close.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::any_of;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;
using LlvmLibcSetnsTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcSetnsTest, InvalidFd) {
  ASSERT_THAT(LIBC_NAMESPACE::setns(-1, 0),
              Fails(any_of(EBADF, EPERM, ENOSYS)));
}

TEST_F(LlvmLibcSetnsTest, InvalidNsType) {
  int fd = LIBC_NAMESPACE::open("/proc/self/ns/uts", O_RDONLY);
  if (fd < 0) {
    LIBC_NAMESPACE::libc_errno = 0;
    return;
  }
  ASSERT_THAT(LIBC_NAMESPACE::setns(fd, -1),
              Fails(any_of(EINVAL, EPERM, ENOSYS)));
  ASSERT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0));
}
