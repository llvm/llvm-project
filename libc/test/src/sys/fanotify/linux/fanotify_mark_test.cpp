//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for fanotify_mark.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/sys_stat_macros.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/libc_errno.h"
#include "src/fcntl/open.h"
#include "src/sys/fanotify/fanotify_mark.h"
#include "src/unistd/close.h"
#include "src/unistd/syscall.h"
#include "src/unistd/unlink.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

#include <linux/fanotify.h>
#include <sys/syscall.h>

using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::any_of;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;
using LlvmLibcFanotifyMarkTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

static int open_unprivileged_fanotify_fd() {
#ifdef FAN_REPORT_FID
  long fd = LIBC_NAMESPACE::syscall(
      SYS_fanotify_init, FAN_CLASS_NOTIF | FAN_CLOEXEC | FAN_REPORT_FID,
      O_RDONLY);
  if (fd >= 0)
    return static_cast<int>(fd);
  libc_errno = 0;
#endif
  long fd_priv = LIBC_NAMESPACE::syscall(
      SYS_fanotify_init, FAN_CLASS_NOTIF | FAN_CLOEXEC, O_RDONLY);
  if (fd_priv >= 0)
    return static_cast<int>(fd_priv);
  return -1;
}

TEST_F(LlvmLibcFanotifyMarkTest, InvalidFd) {
  auto test_file = libc_make_test_file_path("fanotify_mark_invalid_fd.test");
  EXPECT_THAT(LIBC_NAMESPACE::fanotify_mark(-1, FAN_MARK_ADD, FAN_OPEN,
                                            AT_FDCWD, test_file),
              Fails(any_of(EBADF, ENOSYS)));
}

TEST_F(LlvmLibcFanotifyMarkTest, NullPathnameWithInvalidFd) {
  EXPECT_THAT(
      LIBC_NAMESPACE::fanotify_mark(-1, FAN_MARK_ADD, FAN_OPEN, -1, nullptr),
      Fails(any_of(EBADF, ENOSYS)));
}

TEST_F(LlvmLibcFanotifyMarkTest, NonFanotifyFd) {
  auto test_file = libc_make_test_file_path("fanotify_mark_non_fanotify.test");
  int fd = LIBC_NAMESPACE::open(test_file, O_CREAT | O_RDWR, S_IRWXU);
  ASSERT_GE(fd, 0);
  LIBC_NAMESPACE::cpp::scope_exit cleanup([&] {
    LIBC_NAMESPACE::close(fd);
    LIBC_NAMESPACE::unlink(test_file);
  });
  ASSERT_ERRNO_SUCCESS();

  EXPECT_THAT(LIBC_NAMESPACE::fanotify_mark(fd, FAN_MARK_ADD, FAN_OPEN,
                                            AT_FDCWD, test_file),
              Fails(any_of(EINVAL, ENOSYS)));
}

TEST_F(LlvmLibcFanotifyMarkTest, AddRemoveAndFlushMark) {
  int fan_fd = open_unprivileged_fanotify_fd();
  if (fan_fd < 0) {
    ASSERT_THAT(fan_fd, Fails(any_of(EPERM, ENOSYS)));
    return;
  }
  LIBC_NAMESPACE::cpp::scope_exit close_fan(
      [&] { LIBC_NAMESPACE::close(fan_fd); });
  ASSERT_ERRNO_SUCCESS();

  auto test_file = libc_make_test_file_path("fanotify_mark_success.test");
  int file_fd = LIBC_NAMESPACE::open(test_file, O_CREAT | O_RDWR, S_IRWXU);
  ASSERT_GE(file_fd, 0);
  LIBC_NAMESPACE::cpp::scope_exit cleanup_file([&] {
    LIBC_NAMESPACE::close(file_fd);
    LIBC_NAMESPACE::unlink(test_file);
  });
  ASSERT_ERRNO_SUCCESS();

  EXPECT_THAT(LIBC_NAMESPACE::fanotify_mark(fan_fd, FAN_MARK_ADD,
                                            FAN_OPEN | FAN_CLOSE_WRITE,
                                            AT_FDCWD, test_file),
              Succeeds(0));
  EXPECT_THAT(LIBC_NAMESPACE::fanotify_mark(fan_fd, FAN_MARK_REMOVE,
                                            FAN_OPEN | FAN_CLOSE_WRITE,
                                            AT_FDCWD, test_file),
              Succeeds(0));
  EXPECT_THAT(LIBC_NAMESPACE::fanotify_mark(fan_fd, FAN_MARK_ADD, FAN_OPEN,
                                            file_fd, nullptr),
              Succeeds(0));
  EXPECT_THAT(LIBC_NAMESPACE::fanotify_mark(fan_fd, FAN_MARK_FLUSH, 0, AT_FDCWD,
                                            nullptr),
              Succeeds(0));
  EXPECT_THAT(LIBC_NAMESPACE::fanotify_mark(
                  fan_fd, FAN_MARK_ADD, uint64_t{1} << 32, AT_FDCWD, test_file),
              Fails(EINVAL));
}
