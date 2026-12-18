//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for freopen.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "hdr/stdio_macros.h"
#include "hdr/types/FILE.h"
#include "hdr/types/size_t.h"
#include "hdr/types/ssize_t.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/macros/properties/os.h"
#include "src/fcntl/fcntl.h"
#include "src/stdio/clearerr.h"
#include "src/stdio/fclose.h"
#include "src/stdio/feof.h"
#include "src/stdio/ferror.h"
#include "src/stdio/fflush.h"
#include "src/stdio/fileno.h"
#include "src/stdio/fmemopen.h"
#include "src/stdio/fopen.h"
#include "src/stdio/fopencookie.h"
#include "src/stdio/fread.h"
#include "src/stdio/freopen.h"
#include "src/stdio/fwrite.h"
#include "src/stdio/remove.h"
#include "src/stdio/stdout.h"
#include "src/unistd/close.h"
#include "src/wchar/fwide.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

#ifdef LIBC_TARGET_OS_IS_LINUX
#include "src/stdio/fdopen.h"
#include "src/unistd/pipe.h"
#include "src/unistd/read.h"
#endif

using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

struct LlvmLibcFreopenTest : public LIBC_NAMESPACE::testing::ErrnoCheckingTest {
  static constexpr size_t VERIFY_BUFFER_SIZE = 128;

  void verify_file_content(const char *filepath, const char *expected) {
    size_t len = 0;
    while (expected[len] != '\0')
      ++len;
    ASSERT_LT(len, VERIFY_BUFFER_SIZE);

    ::FILE *file = LIBC_NAMESPACE::fopen(filepath, "r");
    ASSERT_FALSE(file == nullptr);
    char read_buf[VERIFY_BUFFER_SIZE] = {0};
    ASSERT_THAT(
        LIBC_NAMESPACE::fread(read_buf, 1, VERIFY_BUFFER_SIZE - 1, file),
        Succeeds(len));
    ASSERT_STREQ(read_buf, expected);
    ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0));
  }
};

TEST_F(LlvmLibcFreopenTest, ReopenFile) {
  const auto FILENAME_A = libc_make_test_file_path("freopen_a.test");
  const auto FILENAME_B = libc_make_test_file_path("freopen_b.test");

  // Step 1: Open file A and write initial content.
  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME_A, "w");
  ASSERT_FALSE(file == nullptr);

  constexpr char CONTENT_A[] = "File A Content";
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(CONTENT_A, 1, sizeof(CONTENT_A) - 1, file),
              Succeeds(sizeof(CONTENT_A) - 1));
  ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0));

  // Step 2: Open file A for reading.
  file = LIBC_NAMESPACE::fopen(FILENAME_A, "r");
  ASSERT_FALSE(file == nullptr);

  // Step 3: Use freopen to redirect stream from file A to file B for writing.
  ::FILE *reopened_file = LIBC_NAMESPACE::freopen(FILENAME_B, "w", file);
  ASSERT_EQ(reopened_file, file);

  // Step 4: Write to reopened stream (file B).
  constexpr char CONTENT_B[] = "File B Content Written via freopen";
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(CONTENT_B, 1, sizeof(CONTENT_B) - 1,
                                     reopened_file),
              Succeeds(sizeof(CONTENT_B) - 1));
  ASSERT_THAT(LIBC_NAMESPACE::fclose(reopened_file), Succeeds(0));

  // Step 5: Verify file B content.
  verify_file_content(FILENAME_B, CONTENT_B);
}

#ifdef LIBC_TARGET_OS_IS_LINUX
TEST_F(LlvmLibcFreopenTest, CloseOnExec) {
  const auto FILENAME =
      libc_make_test_file_path("freopen_close_on_exec_enabled.test");

  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME, "w");
  ASSERT_NE(file, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_file(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0)); });
  ASSERT_THAT(LIBC_NAMESPACE::fcntl(LIBC_NAMESPACE::fileno(file), F_GETFD),
              Succeeds(0));

  ASSERT_EQ(LIBC_NAMESPACE::freopen(FILENAME, "we", file), file);
  EXPECT_THAT(LIBC_NAMESPACE::fcntl(LIBC_NAMESPACE::fileno(file), F_GETFD),
              Succeeds(FD_CLOEXEC));
}

TEST_F(LlvmLibcFreopenTest, ClearCloseOnExec) {
  const auto FILENAME =
      libc_make_test_file_path("freopen_close_on_exec_cleared.test");

  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME, "we");
  ASSERT_NE(file, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_file(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0)); });
  ASSERT_THAT(LIBC_NAMESPACE::fcntl(LIBC_NAMESPACE::fileno(file), F_GETFD),
              Succeeds(FD_CLOEXEC));

  ASSERT_EQ(LIBC_NAMESPACE::freopen(FILENAME, "w", file), file);
  EXPECT_THAT(LIBC_NAMESPACE::fcntl(LIBC_NAMESPACE::fileno(file), F_GETFD),
              Succeeds(0));
}
#endif

TEST_F(LlvmLibcFreopenTest, NullFilenameModeChange) {
  const auto FILENAME = libc_make_test_file_path("freopen_null_filename.test");

  // Step 1: Open file with write-update mode.
  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME, "w+");
  ASSERT_FALSE(file == nullptr);

  constexpr char INITIAL_CONTENT[] = "Initial Data ";
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(INITIAL_CONTENT, 1,
                                     sizeof(INITIAL_CONTENT) - 1, file),
              Succeeds(sizeof(INITIAL_CONTENT) - 1));

  // Step 2: Change mode with filename == nullptr to append.
  ::FILE *reopened = LIBC_NAMESPACE::freopen(nullptr, "a", file);
  ASSERT_EQ(reopened, file);

  // Step 3: Write appended content.
  constexpr char APPENDED_CONTENT[] = "Appended Data";
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(APPENDED_CONTENT, 1,
                                     sizeof(APPENDED_CONTENT) - 1, reopened),
              Succeeds(sizeof(APPENDED_CONTENT) - 1));
  ASSERT_THAT(LIBC_NAMESPACE::fclose(reopened), Succeeds(0));

  // Step 4: Verify combined content.
  verify_file_content(FILENAME, "Initial Data Appended Data");
}

TEST_F(LlvmLibcFreopenTest, NullFilenameInvalidModeChange) {
  const auto FILENAME =
      libc_make_test_file_path("freopen_invalid_mode_change.test");

  // Open file read-only.
  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME, "w");
  ASSERT_FALSE(file == nullptr);
  ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0));

  file = LIBC_NAMESPACE::fopen(FILENAME, "r");
  ASSERT_FALSE(file == nullptr);

  // Attempt incompatible mode change (r to w with filename == nullptr).
  ASSERT_THAT(LIBC_NAMESPACE::freopen(nullptr, "w", file),
              Fails(EBADF, static_cast<void *>(nullptr)));

  // Attempt incompatible mode change (r to w+ with filename == nullptr).
  ASSERT_THAT(LIBC_NAMESPACE::freopen(nullptr, "w+", file),
              Fails(EBADF, static_cast<void *>(nullptr)));

  ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0));
}

#if defined(LIBC_TARGET_OS_IS_POSIX) || defined(LIBC_TARGET_OS_IS_LINUX)
TEST_F(LlvmLibcFreopenTest, InvalidModeFailure) {
  const auto FILENAME = libc_make_test_file_path("freopen_invalid_mode.test");

  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME, "w");
  ASSERT_FALSE(file == nullptr);

  int old_fd = LIBC_NAMESPACE::fileno(file);
  ASSERT_GE(old_fd, 0);

  ASSERT_THAT(LIBC_NAMESPACE::freopen(FILENAME, "invalid_mode_str", file),
              Fails(EINVAL, static_cast<void *>(nullptr)));

  // Per POSIX spec, original stream fd was closed on filename != nullptr
  // freopen attempt.
  ASSERT_THAT(LIBC_NAMESPACE::fcntl(old_fd, F_GETFL), Fails(EBADF, -1));

  // Clean up stream object to avoid memory leaks.
  ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Fails(EBADF, EOF));
}
#endif

#if defined(LIBC_TARGET_OS_IS_POSIX) || defined(LIBC_TARGET_OS_IS_LINUX)
TEST_F(LlvmLibcFreopenTest, NonExistentFileFailure) {
  auto EXISTING_FILE = libc_make_test_file_path("freopen_existing.test");
  auto NON_EXISTENT_FILE =
      libc_make_test_file_path("freopen_does_not_exist.test");

  ::FILE *file = LIBC_NAMESPACE::fopen(EXISTING_FILE, "w");
  ASSERT_FALSE(file == nullptr);

  int old_fd = LIBC_NAMESPACE::fileno(file);
  ASSERT_GT(old_fd, 0);

  // Attempt to freopen a non-existent file in read-update mode (no O_CREAT).
  ASSERT_THAT(LIBC_NAMESPACE::freopen(NON_EXISTENT_FILE, "r+", file),
              Fails(ENOENT, static_cast<void *>(nullptr)));

  // Per POSIX spec: The original stream fd is closed even if open fails, and
  // the stream mode is reset so subsequent I/O fails with EBADF.
  ASSERT_THAT(LIBC_NAMESPACE::fcntl(old_fd, F_GETFL), Fails(EBADF, -1));
  char buf[4] = {};
  EXPECT_THAT(LIBC_NAMESPACE::fwrite("x", 1, 1, file), Fails<size_t>(EBADF, 0));
  EXPECT_THAT(LIBC_NAMESPACE::fread(buf, 1, 1, file), Fails<size_t>(EBADF, 0));

  // Clean up stream object to avoid memory leaks.
  ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Fails(EBADF, EOF));
}
#endif // LIBC_TARGET_OS_IS_POSIX || LIBC_TARGET_OS_IS_LINUX

TEST_F(LlvmLibcFreopenTest, FlushBeforeReopenTest) {
  const auto FILENAME_A = libc_make_test_file_path("freopen_flush_a.test");
  const auto FILENAME_B = libc_make_test_file_path("freopen_flush_b.test");

  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME_A, "w");
  ASSERT_FALSE(file == nullptr);

  constexpr char DIRTY_DATA[] = "Buffered data before freopen";
  ASSERT_THAT(
      LIBC_NAMESPACE::fwrite(DIRTY_DATA, 1, sizeof(DIRTY_DATA) - 1, file),
      Succeeds(sizeof(DIRTY_DATA) - 1));

  // freopen must flush unwritten buffered data to FILENAME_A before reopening
  ::FILE *reopened = LIBC_NAMESPACE::freopen(FILENAME_B, "w", file);
  ASSERT_EQ(reopened, file);
  ASSERT_THAT(LIBC_NAMESPACE::fclose(reopened), Succeeds(0));

  // Verify FILENAME_A received the flushed dirty buffer
  verify_file_content(FILENAME_A, DIRTY_DATA);
}

TEST_F(LlvmLibcFreopenTest, ClearFlagsTest) {
  const auto FILENAME_A = libc_make_test_file_path("freopen_flags_a.test");
  const auto FILENAME_B = libc_make_test_file_path("freopen_flags_b.test");

  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME_A, "w");
  ASSERT_FALSE(file == nullptr);
  constexpr char SHORT_DATA[] = "X";
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(SHORT_DATA, 1, 1, file),
              Succeeds(static_cast<size_t>(1)));
  ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0));

  // Trigger EOF on file
  file = LIBC_NAMESPACE::fopen(FILENAME_A, "r");
  ASSERT_FALSE(file == nullptr);
  char buf[4];
  LIBC_NAMESPACE::fread(buf, 1, sizeof(buf), file);
  ASSERT_NE(LIBC_NAMESPACE::feof(file), 0);

  // freopen must clear EOF and error indicators
  ::FILE *reopened = LIBC_NAMESPACE::freopen(FILENAME_B, "w", file);
  ASSERT_EQ(reopened, file);
  ASSERT_EQ(LIBC_NAMESPACE::feof(reopened), 0);
  ASSERT_EQ(LIBC_NAMESPACE::ferror(reopened), 0);

  ASSERT_THAT(LIBC_NAMESPACE::fclose(reopened), Succeeds(0));
}

#if defined(LIBC_TARGET_OS_IS_POSIX) || defined(LIBC_TARGET_OS_IS_LINUX)
TEST_F(LlvmLibcFreopenTest, NullFilenameBadFdTest) {
  const auto FILENAME = libc_make_test_file_path("freopen_bad_fd.test");

  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME, "w");
  ASSERT_FALSE(file == nullptr);

  int fd = LIBC_NAMESPACE::fileno(file);
  ASSERT_GT(fd, 0);
  // Manually close underlying fd to simulate bad file descriptor state
  ASSERT_THAT(LIBC_NAMESPACE::close(fd), Succeeds(0));

  // freopen with filename == nullptr on invalid fd should return nullptr +
  // EBADF
  ASSERT_THAT(LIBC_NAMESPACE::freopen(nullptr, "a", file),
              Fails(EBADF, static_cast<void *>(nullptr)));

  // Clean up stream object to avoid memory leaks.
  ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Fails(EBADF, EOF));
}
#endif // LIBC_TARGET_OS_IS_POSIX || LIBC_TARGET_OS_IS_LINUX

TEST_F(LlvmLibcFreopenTest, ResetOrientationTest) {
  const auto FILENAME_A = libc_make_test_file_path("freopen_orient_a.test");
  const auto FILENAME_B = libc_make_test_file_path("freopen_orient_b.test");

  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME_A, "w");
  ASSERT_FALSE(file == nullptr);

  // Set wide orientation
  ASSERT_GT(LIBC_NAMESPACE::fwide(file, 1), 0);

  // freopen must reset orientation to 0 (unoriented)
  ::FILE *reopened = LIBC_NAMESPACE::freopen(FILENAME_B, "w", file);
  ASSERT_EQ(reopened, file);
  ASSERT_THAT(LIBC_NAMESPACE::fwide(reopened, 0), Succeeds(0));

  ASSERT_THAT(LIBC_NAMESPACE::fclose(reopened), Succeeds(0));
}

#if defined(LIBC_TARGET_OS_IS_POSIX) || defined(LIBC_TARGET_OS_IS_LINUX)
TEST_F(LlvmLibcFreopenTest, ReopenAfterExternalCloseSameFd) {
  const auto FILENAME = libc_make_test_file_path("freopen_ext_close.test");

  ::FILE *file = LIBC_NAMESPACE::fopen(FILENAME, "w");
  ASSERT_NE(file, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_file(
      [&] { (void)LIBC_NAMESPACE::fclose(file); });

  int old_fd = LIBC_NAMESPACE::fileno(file);
  ASSERT_GE(old_fd, 0);

  // Externally close old_fd so open() inside freopen() reuses the same fd
  // number (where dup3(fd, fd, ...) would otherwise fail with EINVAL).
  ASSERT_THAT(LIBC_NAMESPACE::close(old_fd), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::freopen(FILENAME, "w", file),
              Succeeds(static_cast<void *>(file)));
  EXPECT_EQ(LIBC_NAMESPACE::fileno(file), old_fd);
  EXPECT_THAT(LIBC_NAMESPACE::fcntl(old_fd, F_GETFD), Succeeds(0));

  // Also test reusing old_fd when close-on-exec ('e') is requested.
  ASSERT_THAT(LIBC_NAMESPACE::close(old_fd), Succeeds(0));
  ASSERT_THAT(LIBC_NAMESPACE::freopen(FILENAME, "we", file),
              Succeeds(static_cast<void *>(file)));
  EXPECT_EQ(LIBC_NAMESPACE::fileno(file), old_fd);
  EXPECT_THAT(LIBC_NAMESPACE::fcntl(old_fd, F_GETFD), Succeeds(FD_CLOEXEC));

  constexpr char MSG[] = "reused fd";
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(MSG, 1, sizeof(MSG) - 1, file),
              Succeeds(sizeof(MSG) - 1));
  close_file.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0));
  verify_file_content(FILENAME, MSG);
}

#ifdef LIBC_TARGET_OS_IS_LINUX
TEST_F(LlvmLibcFreopenTest, NullFilenameAppendOnPipeSucceeds) {
  int pipe_fds[2] = {-1, -1};
  ASSERT_THAT(LIBC_NAMESPACE::pipe(pipe_fds), Succeeds(0));
  LIBC_NAMESPACE::cpp::scope_exit close_read(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::close(pipe_fds[0]), Succeeds(0)); });
  LIBC_NAMESPACE::cpp::scope_exit close_write(
      [&] { EXPECT_THAT(LIBC_NAMESPACE::close(pipe_fds[1]), Succeeds(0)); });

  ::FILE *file = LIBC_NAMESPACE::fdopen(pipe_fds[1], "w");
  ASSERT_NE(file, nullptr);
  close_write.release();
  LIBC_NAMESPACE::cpp::scope_exit close_file(
      [&] { (void)LIBC_NAMESPACE::fclose(file); });

  constexpr char FIRST[] = "pipe ";
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(FIRST, 1, sizeof(FIRST) - 1, file),
              Succeeds(sizeof(FIRST) - 1));

  // Transitioning a pipe to append mode sets O_APPEND without requiring a seek.
  ASSERT_THAT(LIBC_NAMESPACE::freopen(nullptr, "a", file),
              Succeeds(static_cast<void *>(file)));
  int flags = LIBC_NAMESPACE::fcntl(pipe_fds[1], F_GETFL);
  ASSERT_ERRNO_SUCCESS();
  EXPECT_EQ(flags & O_APPEND, O_APPEND);

  constexpr char SECOND[] = "ok";
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(SECOND, 1, sizeof(SECOND) - 1, file),
              Succeeds(sizeof(SECOND) - 1));
  close_file.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(file), Succeeds(0));

  constexpr char EXPECTED[] = "pipe ok";
  char buf[sizeof(EXPECTED)] = {};
  ASSERT_THAT(LIBC_NAMESPACE::read(pipe_fds[0], buf, sizeof(EXPECTED) - 1),
              Succeeds(static_cast<ssize_t>(sizeof(EXPECTED) - 1)));
  EXPECT_STREQ(buf, EXPECTED);
}
#endif // LIBC_TARGET_OS_IS_LINUX

TEST_F(LlvmLibcFreopenTest, StdoutRedirectionTest) {
  const auto FILENAME = libc_make_test_file_path("freopen_stdout.test");

  int stdout_fd = LIBC_NAMESPACE::fileno(LIBC_NAMESPACE::stdout);
  ASSERT_EQ(stdout_fd, 1);

  // Redirect stdout to FILENAME
  ::FILE *reopened =
      LIBC_NAMESPACE::freopen(FILENAME, "w", LIBC_NAMESPACE::stdout);
  ASSERT_EQ(reopened, static_cast<::FILE *>(LIBC_NAMESPACE::stdout));

  // Verify fileno(stdout) is preserved as 1
  ASSERT_EQ(LIBC_NAMESPACE::fileno(LIBC_NAMESPACE::stdout), 1);

  constexpr char MSG[] = "Redirected Stdout";
  ASSERT_THAT(
      LIBC_NAMESPACE::fwrite(MSG, 1, sizeof(MSG) - 1, LIBC_NAMESPACE::stdout),
      Succeeds(sizeof(MSG) - 1));
  ASSERT_THAT(LIBC_NAMESPACE::fflush(LIBC_NAMESPACE::stdout), Succeeds(0));

  // Verify file content
  verify_file_content(FILENAME, MSG);
}

TEST_F(LlvmLibcFreopenTest, StdoutFailureTest) {
  auto NON_EXISTENT_FILE = libc_make_test_file_path("freopen_stdout_fail.test");

  // Attempt to freopen non-existent file on stdout.
  // This must return nullptr + ENOENT without attempting to free the static
  // stdout object.
  ASSERT_THAT(
      LIBC_NAMESPACE::freopen(NON_EXISTENT_FILE, "r", LIBC_NAMESPACE::stdout),
      Fails(ENOENT, static_cast<void *>(nullptr)));
}
#endif

TEST_F(LlvmLibcFreopenTest, ReopenFmemopenStream) {
  const auto FILENAME = libc_make_test_file_path("freopen_fmemopen.test");
  const auto NON_EXISTENT =
      libc_make_test_file_path("freopen_fmemopen_missing.test");
  char storage[16] = {0};
  ::FILE *mem_file = LIBC_NAMESPACE::fmemopen(storage, sizeof(storage), "w+");
  ASSERT_NE(mem_file, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_mem_file(
      [&] { (void)LIBC_NAMESPACE::fclose(mem_file); });

  ASSERT_THAT(LIBC_NAMESPACE::freopen(nullptr, "invalid", mem_file),
              Fails(EINVAL, static_cast<void *>(nullptr)));
  ASSERT_THAT(LIBC_NAMESPACE::freopen(nullptr, "r", mem_file),
              Fails(EBADF, static_cast<void *>(nullptr)));

  ASSERT_THAT(LIBC_NAMESPACE::fwrite("abc", 1, 3, mem_file),
              Succeeds(static_cast<size_t>(3)));
  EXPECT_EQ(storage[0], '\0');

  constexpr char FILE_CONTENT[] = "Reopened from fmemopen";
  ASSERT_THAT(LIBC_NAMESPACE::freopen(FILENAME, "w", mem_file),
              Succeeds(static_cast<void *>(mem_file)));
  LIBC_NAMESPACE::cpp::scope_exit remove_file(
      [&] { (void)LIBC_NAMESPACE::remove(FILENAME); });
  EXPECT_STREQ(storage, "abc");
  EXPECT_GE(LIBC_NAMESPACE::fileno(mem_file), 0);
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(FILE_CONTENT, 1, sizeof(FILE_CONTENT) - 1,
                                     mem_file),
              Succeeds(sizeof(FILE_CONTENT) - 1));

  close_mem_file.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(mem_file), Succeeds(0));
  verify_file_content(FILENAME, FILE_CONTENT);
  remove_file.release();
  ASSERT_THAT(LIBC_NAMESPACE::remove(FILENAME), Succeeds(0));

  // Verify an fmemopen stream owning its heap buffer releases it cleanly even
  // when reopening onto a path fails (leaving fileno and fclose with EBADF).
  ::FILE *owned_mem = LIBC_NAMESPACE::fmemopen(nullptr, 16, "w+");
  ASSERT_NE(owned_mem, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_owned_mem(
      [&] { (void)LIBC_NAMESPACE::fclose(owned_mem); });
  ASSERT_THAT(LIBC_NAMESPACE::freopen(NON_EXISTENT, "r", owned_mem),
              Fails(ENOENT, static_cast<void *>(nullptr)));
  EXPECT_THAT(LIBC_NAMESPACE::fileno(owned_mem), Fails(EBADF, -1));
  close_owned_mem.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(owned_mem), Fails(EBADF, EOF));

  // Invalid mode with a non-null path must also detach and release storage.
  ::FILE *invalid_mode_mem = LIBC_NAMESPACE::fmemopen(nullptr, 16, "w+");
  ASSERT_NE(invalid_mode_mem, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_invalid_mode_mem(
      [&] { (void)LIBC_NAMESPACE::fclose(invalid_mode_mem); });
  ASSERT_THAT(LIBC_NAMESPACE::freopen(FILENAME, "invalid", invalid_mode_mem),
              Fails(EINVAL, static_cast<void *>(nullptr)));
  close_invalid_mode_mem.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(invalid_mode_mem), Fails(EBADF, EOF));
}

struct CookieReopenState {
  size_t writes = 0;
  size_t closes = 0;
};

static ssize_t count_cookie_writes(void *cookie, const char *, size_t size) {
  ++static_cast<CookieReopenState *>(cookie)->writes;
  return static_cast<ssize_t>(size);
}

static int count_cookie_closes(void *cookie) {
  ++static_cast<CookieReopenState *>(cookie)->closes;
  return 0;
}

TEST_F(LlvmLibcFreopenTest, ReopenCookieStream) {
  const auto FILENAME = libc_make_test_file_path("freopen_cookie_stream.test");
  const auto NON_EXISTENT =
      libc_make_test_file_path("freopen_cookie_missing.test");

  CookieReopenState state;
  constexpr cookie_io_functions_t COOKIE_FUNCS = {
      nullptr, &count_cookie_writes, nullptr, &count_cookie_closes};
  ::FILE *cookie_file = LIBC_NAMESPACE::fopencookie(&state, "r+", COOKIE_FUNCS);
  ASSERT_NE(cookie_file, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_cookie(
      [&] { (void)LIBC_NAMESPACE::fclose(cookie_file); });

  // freopen(nullptr, ...) fails without closing the cookie stream.
  ASSERT_THAT(LIBC_NAMESPACE::freopen(nullptr, "invalid", cookie_file),
              Fails(EINVAL, static_cast<void *>(nullptr)));
  ASSERT_THAT(LIBC_NAMESPACE::freopen(nullptr, "r", cookie_file),
              Fails(EBADF, static_cast<void *>(nullptr)));
  EXPECT_EQ(state.writes, static_cast<size_t>(0));
  EXPECT_EQ(state.closes, static_cast<size_t>(0));

  ASSERT_THAT(LIBC_NAMESPACE::fwrite("abc", 1, 3, cookie_file),
              Succeeds(static_cast<size_t>(3)));
  EXPECT_EQ(state.writes, static_cast<size_t>(0));

  // freopen(path, ...) flushes, invokes ops.close, and rebinds to the file.
  constexpr char FILE_CONTENT[] = "Reopened from fopencookie";
  ASSERT_THAT(LIBC_NAMESPACE::freopen(FILENAME, "w", cookie_file),
              Succeeds(static_cast<void *>(cookie_file)));
  LIBC_NAMESPACE::cpp::scope_exit remove_file(
      [&] { (void)LIBC_NAMESPACE::remove(FILENAME); });
  EXPECT_EQ(state.writes, static_cast<size_t>(1));
  EXPECT_EQ(state.closes, static_cast<size_t>(1));
  EXPECT_GE(LIBC_NAMESPACE::fileno(cookie_file), 0);

  ASSERT_THAT(LIBC_NAMESPACE::fwrite(FILE_CONTENT, 1, sizeof(FILE_CONTENT) - 1,
                                     cookie_file),
              Succeeds(sizeof(FILE_CONTENT) - 1));
  close_cookie.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(cookie_file), Succeeds(0));
  // Closing the reopened stream must not invoke cookie close a second time.
  EXPECT_EQ(state.closes, static_cast<size_t>(1));
  verify_file_content(FILENAME, FILE_CONTENT);
  remove_file.release();
  ASSERT_THAT(LIBC_NAMESPACE::remove(FILENAME), Succeeds(0));

  // Failed freopen(path, ...) still detaches and invokes ops.close once.
  CookieReopenState fail_state;
  ::FILE *fail_cookie =
      LIBC_NAMESPACE::fopencookie(&fail_state, "r+", COOKIE_FUNCS);
  ASSERT_NE(fail_cookie, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_fail_cookie(
      [&] { (void)LIBC_NAMESPACE::fclose(fail_cookie); });
  ASSERT_THAT(LIBC_NAMESPACE::freopen(NON_EXISTENT, "r", fail_cookie),
              Fails(ENOENT, static_cast<void *>(nullptr)));
  EXPECT_EQ(fail_state.closes, static_cast<size_t>(1));
  EXPECT_THAT(LIBC_NAMESPACE::fileno(fail_cookie), Fails(EBADF, -1));
  close_fail_cookie.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(fail_cookie), Fails(EBADF, EOF));
  EXPECT_EQ(fail_state.closes, static_cast<size_t>(1));
}

TEST_F(LlvmLibcFreopenTest, NullStreamFailure) {
  const auto FILENAME = libc_make_test_file_path("freopen_null_stream.test");
  const char *fn = FILENAME;

  EXPECT_DEATH([=] { LIBC_NAMESPACE::freopen(fn, "r", nullptr); },
               WITH_SIGNAL(-1));
}
