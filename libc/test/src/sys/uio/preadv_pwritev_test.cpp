//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "hdr/sys_stat_macros.h"
#include "hdr/types/struct_iovec.h"
#include "src/fcntl/open.h"
#include "src/sys/uio/preadv.h"
#include "src/sys/uio/pwritev.h"
#include "src/unistd/close.h"
#include "src/unistd/lseek.h"
#include "src/unistd/unlink.h"
#include "src/unistd/write.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcSysUioPreadvPwritevTest =
    LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcSysUioPreadvPwritevTest, PWritevAndPReadvTest) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

  constexpr const char *FILENAME = "preadv_pwritev.test";
  auto TEST_FILE = libc_make_test_file_path(FILENAME);

  int fd = LIBC_NAMESPACE::open(TEST_FILE, O_RDWR | O_CREAT | O_TRUNC, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GT(fd, 0);

  constexpr char INITIAL[] = "0123456789";
  ASSERT_THAT(LIBC_NAMESPACE::write(fd, INITIAL, sizeof(INITIAL) - 1),
              Succeeds(static_cast<ssize_t>(sizeof(INITIAL) - 1)));

  // Record current file offset after initial write.
  ASSERT_THAT(LIBC_NAMESPACE::lseek(fd, 0, SEEK_SET), Succeeds(off_t(0)));

  const char part1[] = "ABC";
  const char part2[] = "DEF";
  struct iovec write_iov[2];
  write_iov[0].iov_base = const_cast<char *>(part1);
  write_iov[0].iov_len = 3;
  write_iov[1].iov_base = const_cast<char *>(part2);
  write_iov[1].iov_len = 3;

  // pwritev at offset 2 should overwrite "234567" with "ABCDEF" without moving
  // the file offset.
  ASSERT_THAT(LIBC_NAMESPACE::pwritev(fd, write_iov, 2, 2),
              Succeeds(ssize_t(6)));
  ASSERT_THAT(LIBC_NAMESPACE::lseek(fd, 0, SEEK_CUR), Succeeds(off_t(0)));

  char read_buf1[4] = {};
  char read_buf2[5] = {};
  struct iovec read_iov[2];
  read_iov[0].iov_base = read_buf1;
  read_iov[0].iov_len = 3;
  read_iov[1].iov_base = read_buf2;
  read_iov[1].iov_len = 4;

  // preadv at offset 2 should read "ABC" and "DEF8" without moving the file
  // offset.
  ASSERT_THAT(LIBC_NAMESPACE::preadv(fd, read_iov, 2, 2), Succeeds(ssize_t(7)));
  ASSERT_THAT(LIBC_NAMESPACE::lseek(fd, 0, SEEK_CUR), Succeeds(off_t(0)));
  EXPECT_STREQ(read_buf1, "ABC");
  EXPECT_STREQ(read_buf2, "DEF8");

  // Negative offsets should fail with EINVAL.
  ASSERT_THAT(LIBC_NAMESPACE::preadv(fd, read_iov, 1, -1),
              Fails(EINVAL, ssize_t(-1)));
  ASSERT_THAT(LIBC_NAMESPACE::pwritev(fd, write_iov, 1, -1),
              Fails(EINVAL, ssize_t(-1)));

  ASSERT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::unlink(TEST_FILE), Succeeds(0));
}

TEST_F(LlvmLibcSysUioPreadvPwritevTest, InvalidFdFails) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;

  char buf[4] = {};
  struct iovec iov{buf, sizeof(buf)};
  ASSERT_THAT(LIBC_NAMESPACE::preadv(-1, &iov, 1, 0),
              Fails(EBADF, ssize_t(-1)));
  ASSERT_THAT(LIBC_NAMESPACE::pwritev(-1, &iov, 1, 0),
              Fails(EBADF, ssize_t(-1)));
}
