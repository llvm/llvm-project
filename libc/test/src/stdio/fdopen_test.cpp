//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for fdopen.
///
//===----------------------------------------------------------------------===//

#include "src/stdio/fdopen.h"

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/stdio_macros.h"
#include "hdr/sys_stat_macros.h" // For S_IRWXU
#include "hdr/types/FILE.h"
#include "hdr/types/off_t.h"
#include "hdr/types/size_t.h"
#include "hdr/types/ssize_t.h"
#include "src/__support/CPP/new.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/alloc-checker.h"
#include "src/__support/libc_errno.h"
#include "src/fcntl/fcntl.h"
#include "src/fcntl/open.h"
#include "src/stdio/fclose.h"
#include "src/stdio/fgets.h"
#include "src/stdio/fputs.h"
#include "src/unistd/close.h"
#include "src/unistd/lseek.h"
#include "src/unistd/pipe.h"
#include "src/unistd/read.h"
#include "src/unistd/write.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcStdioFdopenTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcStdioFdopenTest, WriteAppendRead) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;
  constexpr const char *TEST_FILE_NAME = "testdata/write_read_append.test";
  auto TEST_FILE = libc_make_test_file_path(TEST_FILE_NAME);
  int fd = LIBC_NAMESPACE::open(TEST_FILE, O_CREAT | O_TRUNC | O_RDWR, S_IRWXU);
  auto *fp = LIBC_NAMESPACE::fdopen(fd, "w");
  ASSERT_ERRNO_SUCCESS();
  ASSERT_NE(fp, nullptr);
  constexpr const char HELLO[] = "Hello";
  LIBC_NAMESPACE::fputs(HELLO, fp);
  LIBC_NAMESPACE::fclose(fp);
  ASSERT_ERRNO_SUCCESS();

  constexpr const char LLVM[] = "LLVM";
  int fd2 = LIBC_NAMESPACE::open(TEST_FILE, O_CREAT | O_RDWR);
  auto *fp2 = LIBC_NAMESPACE::fdopen(fd2, "a");
  ASSERT_ERRNO_SUCCESS();
  ASSERT_NE(fp2, nullptr);
  LIBC_NAMESPACE::fputs(LLVM, fp2);
  LIBC_NAMESPACE::fclose(fp2);
  ASSERT_ERRNO_SUCCESS();

  int fd3 = LIBC_NAMESPACE::open(TEST_FILE, O_CREAT | O_RDWR);
  auto *fp3 = LIBC_NAMESPACE::fdopen(fd3, "r");
  char buffer[10];
  LIBC_NAMESPACE::fgets(buffer, sizeof(buffer), fp3);
  ASSERT_STREQ("HelloLLVM", buffer);
  LIBC_NAMESPACE::fclose(fp3);
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcStdioFdopenTest, InvalidFd) {
  constexpr const char *TEST_FILE_NAME = "testdata/invalid_fd.test";
  auto TEST_FILE = libc_make_test_file_path(TEST_FILE_NAME);
  int fd = LIBC_NAMESPACE::open(TEST_FILE, O_CREAT | O_TRUNC);
  LIBC_NAMESPACE::close(fd);
  // With `fd` already closed, `fdopen` should fail and set the `errno` to EBADF
  auto *fp = LIBC_NAMESPACE::fdopen(fd, "r");
  ASSERT_ERRNO_EQ(EBADF);
  ASSERT_EQ(fp, nullptr);
}

TEST_F(LlvmLibcStdioFdopenTest, InvalidMode) {
  constexpr const char *TEST_FILE_NAME = "testdata/invalid_mode.test";
  auto TEST_FILE = libc_make_test_file_path(TEST_FILE_NAME);
  int fd = LIBC_NAMESPACE::open(TEST_FILE, O_CREAT | O_RDONLY, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GT(fd, 0);

  // `Mode` must be one of "r", "w" or "a"
  auto *fp = LIBC_NAMESPACE::fdopen(fd, "m+");
  ASSERT_ERRNO_EQ(EINVAL);
  ASSERT_EQ(fp, nullptr);

  // If the mode argument is invalid, then `fdopen` returns a nullptr and sets
  // the `errno` to EINVAL. In this case the `mode` param can only be "r" or
  // "r+"
  auto *fp2 = LIBC_NAMESPACE::fdopen(fd, "w");
  ASSERT_ERRNO_EQ(EINVAL);
  ASSERT_EQ(fp2, nullptr);
  LIBC_NAMESPACE::close(fd);
  ASSERT_ERRNO_SUCCESS();
}

TEST_F(LlvmLibcStdioFdopenTest, CloseOnExecPreservedWithoutModifier) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;
  constexpr const char *TEST_FILE_NAME =
      "testdata/close_on_exec_preserved.test";
  auto TEST_FILE = libc_make_test_file_path(TEST_FILE_NAME);
  int fd =
      LIBC_NAMESPACE::open(TEST_FILE, O_CREAT | O_WRONLY | O_CLOEXEC, S_IRWXU);
  ASSERT_GE(fd, 0);

  FILE *file = LIBC_NAMESPACE::fdopen(fd, "w");
  LIBC_NAMESPACE::cpp::scope_exit close_file([&] {
    if (file != nullptr)
      EXPECT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0));
    else
      EXPECT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0));
  });
  ASSERT_NE(file, nullptr);
  EXPECT_THAT(LIBC_NAMESPACE::fcntl(fd, F_GETFD), Succeeds(FD_CLOEXEC));
}

TEST_F(LlvmLibcStdioFdopenTest, CloseOnExecEnabledByModifier) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;
  constexpr const char *TEST_FILE_NAME = "testdata/close_on_exec_enabled.test";
  auto TEST_FILE = libc_make_test_file_path(TEST_FILE_NAME);
  int fd = LIBC_NAMESPACE::open(TEST_FILE, O_CREAT | O_WRONLY, S_IRWXU);
  ASSERT_GE(fd, 0);

  FILE *file = LIBC_NAMESPACE::fdopen(fd, "we");
  LIBC_NAMESPACE::cpp::scope_exit close_file([&] {
    if (file != nullptr)
      EXPECT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0));
    else
      EXPECT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0));
  });
  ASSERT_NE(file, nullptr);
  EXPECT_THAT(LIBC_NAMESPACE::fcntl(fd, F_GETFD), Succeeds(FD_CLOEXEC));
}

TEST_F(LlvmLibcStdioFdopenTest, AppendOnPipeSucceeds) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

  int pipe_fds[2] = {-1, -1};
  ASSERT_THAT(LIBC_NAMESPACE::pipe(pipe_fds), Succeeds(0));
  LIBC_NAMESPACE::cpp::scope_exit close_read(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::close(pipe_fds[0]), Succeeds(0)); });
  LIBC_NAMESPACE::cpp::scope_exit close_write(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::close(pipe_fds[1]), Succeeds(0)); });

  FILE *fp = LIBC_NAMESPACE::fdopen(pipe_fds[1], "ae");
  ASSERT_NE(fp, nullptr);
  close_write.release();
  LIBC_NAMESPACE::cpp::scope_exit close_file(
      [&] { (void)LIBC_NAMESPACE::fclose(fp); });

  int flags = LIBC_NAMESPACE::fcntl(pipe_fds[1], F_GETFL);
  ASSERT_ERRNO_SUCCESS();
  EXPECT_EQ(flags & O_APPEND, O_APPEND);
  EXPECT_THAT(LIBC_NAMESPACE::fcntl(pipe_fds[1], F_GETFD),
              Succeeds(FD_CLOEXEC));

  constexpr char MSG[] = "pipe";
  ASSERT_GE(LIBC_NAMESPACE::fputs(MSG, fp), 0);
  ASSERT_ERRNO_SUCCESS();
  close_file.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(fp), Succeeds(0));

  char buf[sizeof(MSG)] = {};
  ASSERT_THAT(LIBC_NAMESPACE::read(pipe_fds[0], buf, sizeof(MSG) - 1),
              Succeeds(static_cast<ssize_t>(sizeof(MSG) - 1)));
  EXPECT_STREQ(buf, MSG);
}

TEST_F(LlvmLibcStdioFdopenTest, AppendPreservesExistingOffset) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

  const auto TEST_FILE =
      libc_make_test_file_path("testdata/append_preserves_offset.test");
  int fd = LIBC_NAMESPACE::open(TEST_FILE, O_CREAT | O_TRUNC | O_RDWR, S_IRWXU);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(fd, 0);
  LIBC_NAMESPACE::cpp::scope_exit close_fd(
      [&] { (void)LIBC_NAMESPACE::close(fd); });

  constexpr char INITIAL[] = "abcdef";
  ASSERT_THAT(LIBC_NAMESPACE::write(fd, INITIAL, sizeof(INITIAL) - 1),
              Succeeds(static_cast<ssize_t>(sizeof(INITIAL) - 1)));
  ASSERT_THAT(LIBC_NAMESPACE::lseek(fd, 2, SEEK_SET), Succeeds(off_t(2)));

  FILE *fp = LIBC_NAMESPACE::fdopen(fd, "a+");
  ASSERT_NE(fp, nullptr);
  close_fd.release();
  LIBC_NAMESPACE::cpp::scope_exit close_file(
      [&] { (void)LIBC_NAMESPACE::fclose(fp); });

  // Per POSIX, fdopen() must preserve the descriptor's current offset rather
  // than seeking to EOF; reads start at offset 2 while writes append to EOF.
  char read_buf[16] = {};
  ASSERT_NE(LIBC_NAMESPACE::fgets(read_buf, sizeof(read_buf), fp), nullptr);
  ASSERT_ERRNO_SUCCESS();
  EXPECT_STREQ(read_buf, "cdef");

  ASSERT_GE(LIBC_NAMESPACE::fputs("XY", fp), 0);
  ASSERT_ERRNO_SUCCESS();
  close_file.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(fp), Succeeds(0));

  int verify_fd = LIBC_NAMESPACE::open(TEST_FILE, O_RDONLY);
  ASSERT_ERRNO_SUCCESS();
  ASSERT_GE(verify_fd, 0);
  LIBC_NAMESPACE::cpp::scope_exit close_verify(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::close(verify_fd), Succeeds(0)); });
  char full_buf[16] = {};
  ASSERT_THAT(LIBC_NAMESPACE::read(verify_fd, full_buf, sizeof(full_buf) - 1),
              Succeeds(ssize_t(8)));
  EXPECT_STREQ(full_buf, "abcdefXY");
}

#if defined(LIBC_FULL_BUILD) && LIBC_TEST_SUBPROCESS_TESTS
TEST_F(LlvmLibcStdioFdopenTest, AllocationFailureLeavesFdUntouched) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

  int pipe_fds[2] = {-1, -1};
  ASSERT_THAT(LIBC_NAMESPACE::pipe(pipe_fds), Succeeds(0));
  LIBC_NAMESPACE::cpp::scope_exit close_read(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::close(pipe_fds[0]), Succeeds(0)); });
  LIBC_NAMESPACE::cpp::scope_exit close_write(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::close(pipe_fds[1]), Succeeds(0)); });

  // Exhaust HermeticTestUtils's fixed 1 MiB bump buffer inside a forked child
  // and verify fdopen(fd, "ae") returns ENOMEM without setting O_APPEND or
  // FD_CLOEXEC on the descriptor.
  EXPECT_EXITS(
      [&] {
        for (size_t i = 0; i < 2048; ++i) {
          LIBC_NAMESPACE::AllocChecker ac;
          uint8_t *chunk = new (ac) uint8_t[1024];
          if (!ac)
            break;
          (void)chunk;
        }
        LIBC_NAMESPACE::libc_errno = 0;
        FILE *fp = LIBC_NAMESPACE::fdopen(pipe_fds[1], "ae");
        if (fp != nullptr || LIBC_NAMESPACE::libc_errno != ENOMEM)
          __builtin_trap();
        int fl = LIBC_NAMESPACE::fcntl(pipe_fds[1], F_GETFL);
        int fd_flags = LIBC_NAMESPACE::fcntl(pipe_fds[1], F_GETFD);
        if (fl < 0 || (fl & O_APPEND) != 0 || fd_flags < 0 ||
            (fd_flags & FD_CLOEXEC) != 0)
          __builtin_trap();
      },
      0);
}
#endif
