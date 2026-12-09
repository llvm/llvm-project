//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for renameat2.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "hdr/stdio_macros.h"
#include "hdr/sys_stat_macros.h"
#include "hdr/types/size_t.h"
#include "hdr/types/ssize_t.h"
#include "hdr/unistd_macros.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/libc_errno.h"
#include "src/fcntl/open.h"
#include "src/stdio/renameat2.h"
#include "src/unistd/access.h"
#include "src/unistd/close.h"
#include "src/unistd/read.h"
#include "src/unistd/unlink.h"
#include "src/unistd/write.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/MemoryMatcher.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::testing::MemoryView;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;
using LlvmLibcRenameat2Test = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcRenameat2Test, CreateAndRenameWithZeroFlags) {
  auto test_filepath0 = libc_make_test_file_path("renameat2.test.file0");
  auto test_filepath1 = libc_make_test_file_path("renameat2.test.file1");

  LIBC_NAMESPACE::cpp::scope_exit cleanup_files([&] {
    LIBC_NAMESPACE::unlink(test_filepath0);
    LIBC_NAMESPACE::unlink(test_filepath1);
    LIBC_NAMESPACE::libc_errno = 0;
  });

  int fd = LIBC_NAMESPACE::open(test_filepath0, O_WRONLY | O_CREAT, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(fd, 0);
  ASSERT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0));

  ASSERT_THAT(LIBC_NAMESPACE::access(test_filepath0, F_OK), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::renameat2(AT_FDCWD, test_filepath0, AT_FDCWD,
                                        test_filepath1, 0),
              Succeeds(0));
  EXPECT_THAT(LIBC_NAMESPACE::access(test_filepath1, F_OK), Succeeds(0));
  EXPECT_THAT(LIBC_NAMESPACE::access(test_filepath0, F_OK), Fails(ENOENT));
}

TEST_F(LlvmLibcRenameat2Test, RenameNoReplace) {
  auto path0 = libc_make_test_file_path("renameat2.noreplace0.test");
  auto path1 = libc_make_test_file_path("renameat2.noreplace1.test");

  LIBC_NAMESPACE::cpp::scope_exit cleanup_files([&] {
    LIBC_NAMESPACE::unlink(path0);
    LIBC_NAMESPACE::unlink(path1);
    LIBC_NAMESPACE::libc_errno = 0;
  });

  int fd0 = LIBC_NAMESPACE::open(path0, O_WRONLY | O_CREAT, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(fd0, 0);
  ASSERT_THAT(LIBC_NAMESPACE::close(fd0), Succeeds(0));

  int fd1 = LIBC_NAMESPACE::open(path1, O_WRONLY | O_CREAT, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(fd1, 0);
  ASSERT_THAT(LIBC_NAMESPACE::close(fd1), Succeeds(0));

  EXPECT_THAT(LIBC_NAMESPACE::renameat2(AT_FDCWD, path0, AT_FDCWD, path1,
                                        RENAME_NOREPLACE),
              Fails(EEXIST));

  ASSERT_THAT(LIBC_NAMESPACE::unlink(path1), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::renameat2(AT_FDCWD, path0, AT_FDCWD, path1,
                                        RENAME_NOREPLACE),
              Succeeds(0));
  EXPECT_THAT(LIBC_NAMESPACE::access(path1, F_OK), Succeeds(0));
  EXPECT_THAT(LIBC_NAMESPACE::access(path0, F_OK), Fails(ENOENT));
}

TEST_F(LlvmLibcRenameat2Test, RenameExchange) {
  auto path0 = libc_make_test_file_path("renameat2.exchange0.test");
  auto path1 = libc_make_test_file_path("renameat2.exchange1.test");
  constexpr char CONTENT0[] = "first";
  constexpr char CONTENT1[] = "second";
  constexpr size_t LEN0 = sizeof(CONTENT0) - 1;
  constexpr size_t LEN1 = sizeof(CONTENT1) - 1;
  constexpr ssize_t SLEN0 = static_cast<ssize_t>(LEN0);
  constexpr ssize_t SLEN1 = static_cast<ssize_t>(LEN1);

  LIBC_NAMESPACE::cpp::scope_exit cleanup_files([&] {
    LIBC_NAMESPACE::unlink(path0);
    LIBC_NAMESPACE::unlink(path1);
    LIBC_NAMESPACE::libc_errno = 0;
  });

  int fd0 = LIBC_NAMESPACE::open(path0, O_WRONLY | O_CREAT | O_TRUNC, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(fd0, 0);
  {
    LIBC_NAMESPACE::cpp::scope_exit close_fd0(
        [&] { EXPECT_THAT(LIBC_NAMESPACE::close(fd0), Succeeds(0)); });
    ASSERT_THAT(LIBC_NAMESPACE::write(fd0, CONTENT0, LEN0), Succeeds(SLEN0));
  }

  int fd1 = LIBC_NAMESPACE::open(path1, O_WRONLY | O_CREAT | O_TRUNC, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(fd1, 0);
  {
    LIBC_NAMESPACE::cpp::scope_exit close_fd1(
        [&] { EXPECT_THAT(LIBC_NAMESPACE::close(fd1), Succeeds(0)); });
    ASSERT_THAT(LIBC_NAMESPACE::write(fd1, CONTENT1, LEN1), Succeeds(SLEN1));
  }

  ASSERT_THAT(LIBC_NAMESPACE::renameat2(AT_FDCWD, path0, AT_FDCWD, path1,
                                        RENAME_EXCHANGE),
              Succeeds(0));

  char buf[16] = {};
  int read_fd0 = LIBC_NAMESPACE::open(path0, O_RDONLY);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(read_fd0, 0);
  {
    LIBC_NAMESPACE::cpp::scope_exit close_read_fd0(
        [&] { EXPECT_THAT(LIBC_NAMESPACE::close(read_fd0), Succeeds(0)); });
    ASSERT_THAT(LIBC_NAMESPACE::read(read_fd0, buf, sizeof(buf)),
                Succeeds(SLEN1));
    EXPECT_MEM_EQ(MemoryView(CONTENT1, LEN1), MemoryView(buf, LEN1));
  }

  int read_fd1 = LIBC_NAMESPACE::open(path1, O_RDONLY);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(read_fd1, 0);
  {
    LIBC_NAMESPACE::cpp::scope_exit close_read_fd1(
        [&] { EXPECT_THAT(LIBC_NAMESPACE::close(read_fd1), Succeeds(0)); });
    ASSERT_THAT(LIBC_NAMESPACE::read(read_fd1, buf, sizeof(buf)),
                Succeeds(SLEN0));
    EXPECT_MEM_EQ(MemoryView(CONTENT0, LEN0), MemoryView(buf, LEN0));
  }
}

TEST_F(LlvmLibcRenameat2Test, ErrorCases) {
  auto nonexistent_src =
      libc_make_test_file_path("renameat2.nonexistent.src.test");
  auto nonexistent_dst =
      libc_make_test_file_path("renameat2.nonexistent.dst.test");

  // Relative paths are required so olddirfd/newdirfd are not ignored.
  EXPECT_THAT(LIBC_NAMESPACE::renameat2(-1, "renameat2.badfd.src", -1,
                                        "renameat2.badfd.dst", 0),
              Fails(EBADF));
  EXPECT_THAT(LIBC_NAMESPACE::renameat2(AT_FDCWD, nonexistent_src, AT_FDCWD,
                                        nonexistent_dst, 0),
              Fails(ENOENT));
  EXPECT_THAT(LIBC_NAMESPACE::renameat2(AT_FDCWD, nonexistent_src, AT_FDCWD,
                                        nonexistent_dst,
                                        RENAME_NOREPLACE | RENAME_EXCHANGE),
              Fails(EINVAL));
}
