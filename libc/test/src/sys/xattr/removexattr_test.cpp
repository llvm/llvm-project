//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/sys_stat_macros.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/libc_errno.h"
#include "src/fcntl/creat.h"
#include "src/sys/xattr/fgetxattr.h"
#include "src/sys/xattr/fremovexattr.h"
#include "src/sys/xattr/fsetxattr.h"
#include "src/sys/xattr/getxattr.h"
#include "src/sys/xattr/lgetxattr.h"
#include "src/sys/xattr/lremovexattr.h"
#include "src/sys/xattr/lsetxattr.h"
#include "src/sys/xattr/removexattr.h"
#include "src/sys/xattr/setxattr.h"
#include "src/unistd/close.h"
#include "src/unistd/symlink.h"
#include "src/unistd/unlink.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

namespace {

using namespace LIBC_NAMESPACE::testing::ErrnoSetterMatcher;
using LlvmLibcRemoveXattrTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;
using LIBC_NAMESPACE::cpp::scope_exit;

TEST_F(LlvmLibcRemoveXattrTest, SetAndRemoveByPathAndFd) {
  const LIBC_NAMESPACE::CString TEST_FILE =
      libc_make_test_file_path("removexattr_testfile.txt");

  LIBC_NAMESPACE::unlink(TEST_FILE);
  LIBC_NAMESPACE::libc_errno = 0;

  int fd = LIBC_NAMESPACE::creat(TEST_FILE, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GT(fd, 0);
  scope_exit cleanup([&] {
    ASSERT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0));
    ASSERT_THAT(LIBC_NAMESPACE::unlink(TEST_FILE), Succeeds(0));
  });

  constexpr const char *ATTR_NAME = "user.llvm_libc_test";
  constexpr const char ATTR_VAL[] = "val";

  if (LIBC_NAMESPACE::setxattr(TEST_FILE, ATTR_NAME, ATTR_VAL, sizeof(ATTR_VAL),
                               0) != 0) {
    if (LIBC_NAMESPACE::libc_errno == ENOTSUP) {
      LIBC_NAMESPACE::libc_errno = 0;
      return;
    }
    ASSERT_ERRNO_SUCCESS();
  }

  ASSERT_THAT(LIBC_NAMESPACE::removexattr(TEST_FILE, ATTR_NAME), Succeeds(0));
  char buf[16];
  ASSERT_THAT(LIBC_NAMESPACE::getxattr(TEST_FILE, ATTR_NAME, buf, sizeof(buf)),
              Fails(ENODATA, ssize_t(-1)));

  ASSERT_THAT(
      LIBC_NAMESPACE::fsetxattr(fd, ATTR_NAME, ATTR_VAL, sizeof(ATTR_VAL), 0),
      Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::fremovexattr(fd, ATTR_NAME), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::fgetxattr(fd, ATTR_NAME, buf, sizeof(buf)),
              Fails(ENODATA, ssize_t(-1)));
}

TEST_F(LlvmLibcRemoveXattrTest, SymlinkLRemoveXattr) {
  const LIBC_NAMESPACE::CString TARGET_FILE =
      libc_make_test_file_path("lremovexattr_target.txt");
  const LIBC_NAMESPACE::CString LINK_FILE =
      libc_make_test_file_path("lremovexattr_link.txt");

  LIBC_NAMESPACE::unlink(LINK_FILE);
  LIBC_NAMESPACE::unlink(TARGET_FILE);
  LIBC_NAMESPACE::libc_errno = 0;

  int fd = LIBC_NAMESPACE::creat(TARGET_FILE, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::symlink(TARGET_FILE, LINK_FILE), Succeeds(0));
  scope_exit cleanup([&] {
    ASSERT_THAT(LIBC_NAMESPACE::unlink(LINK_FILE), Succeeds(0));
    ASSERT_THAT(LIBC_NAMESPACE::unlink(TARGET_FILE), Succeeds(0));
  });

  constexpr const char *ATTR_NAME = "user.llvm_libc_link";
  constexpr const char ATTR_VAL[] = "v";

  if (LIBC_NAMESPACE::lsetxattr(LINK_FILE, ATTR_NAME, ATTR_VAL,
                                sizeof(ATTR_VAL), 0) != 0) {
    if (LIBC_NAMESPACE::libc_errno == ENOTSUP ||
        LIBC_NAMESPACE::libc_errno == EPERM) {
      LIBC_NAMESPACE::libc_errno = 0;
      return;
    }
    ASSERT_ERRNO_SUCCESS();
  }

  ASSERT_THAT(LIBC_NAMESPACE::lremovexattr(LINK_FILE, ATTR_NAME), Succeeds(0));
  char buf[16];
  ASSERT_THAT(LIBC_NAMESPACE::lgetxattr(LINK_FILE, ATTR_NAME, buf, sizeof(buf)),
              Fails(ENODATA, ssize_t(-1)));
}

TEST_F(LlvmLibcRemoveXattrTest, ErrorConditions) {
  ASSERT_THAT(LIBC_NAMESPACE::fremovexattr(-1, "user.test"), Fails(EBADF));
  ASSERT_THAT(
      LIBC_NAMESPACE::removexattr("/nonexistent_llvm_libc_path", "user.test"),
      Fails(ENOENT));
  ASSERT_THAT(
      LIBC_NAMESPACE::lremovexattr("/nonexistent_llvm_libc_path", "user.test"),
      Fails(ENOENT));
}

} // namespace
