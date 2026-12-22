//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for fanotify_init.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "src/__support/CPP/scope.h"
#include "src/fcntl/fcntl.h"
#include "src/sys/fanotify/fanotify_init.h"
#include "src/unistd/close.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"
#include <linux/fanotify.h>

using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::any_of;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;
using LlvmLibcFanotifyInitTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcFanotifyInitTest, Basic) {
  int fd = LIBC_NAMESPACE::fanotify_init(
      FAN_CLASS_NOTIF | FAN_REPORT_FID | FAN_CLOEXEC | FAN_NONBLOCK, O_RDONLY);
  if (fd < 0) {
    // Unprivileged FID-mode fanotify requires Linux >= 5.13 and may be blocked
    // in restricted sandboxes.
    ASSERT_THAT(fd, Fails(any_of(EPERM, ENOSYS)));
    return;
  }
  LIBC_NAMESPACE::cpp::scope_exit close_fd(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0)); });
  ASSERT_ERRNO_SUCCESS();

  int fd_flags = LIBC_NAMESPACE::fcntl(fd, F_GETFD);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(fd_flags, 0);
  EXPECT_EQ(fd_flags & FD_CLOEXEC, FD_CLOEXEC);

  int file_flags = LIBC_NAMESPACE::fcntl(fd, F_GETFL);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(file_flags, 0);
  EXPECT_EQ(file_flags & O_NONBLOCK, O_NONBLOCK);
}

TEST_F(LlvmLibcFanotifyInitTest, InvalidEventFlags) {
  // Restricted sandboxes (e.g. seccomp), older kernels without CAP_SYS_ADMIN,
  // and QEMU user-mode emulation may reject fanotify_init before validating
  // event_f_flags.
  ASSERT_THAT(LIBC_NAMESPACE::fanotify_init(FAN_CLASS_NOTIF | FAN_REPORT_FID,
                                            O_ACCMODE),
              Fails(any_of(EINVAL, EPERM, ENOSYS)));
}
