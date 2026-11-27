//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for the fopencookie function.
///
//===----------------------------------------------------------------------===//

#include "src/stdio/clearerr.h"
#include "src/stdio/fclose.h"
#include "src/stdio/feof.h"
#include "src/stdio/ferror.h"
#include "src/stdio/fflush.h"
#include "src/stdio/fileno.h"
#include "src/stdio/fopencookie.h"
#include "src/stdio/fread.h"
#include "src/stdio/fseek.h"
#include "src/stdio/fwrite.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/MemoryMatcher.h"
#include "test/UnitTest/Test.h"

#include "hdr/errno_macros.h"
#include "hdr/stdio_macros.h"
#include "hdr/types/off_t.h"
#include "hdr/types/size_t.h"
#include "hdr/types/ssize_t.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/libc_errno.h"

using LlvmLibcFOpenCookieTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;
using MemoryView = LIBC_NAMESPACE::testing::MemoryView;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

struct StringStream {
  char *buf;
  size_t bufsize; // Size of buf
  size_t endpos;  // 1 more than current fill size
  size_t offset;  // Current read/write location
};

ssize_t write_ss(void *cookie, const char *buf, size_t size) {
  auto *ss = reinterpret_cast<StringStream *>(cookie);
  if (ss->offset + size > ss->bufsize)
    ss->buf =
        reinterpret_cast<char *>(realloc(ss->buf, (ss->offset + size) * 2));
  for (size_t i = 0; i < size; ++i, ss->offset += 1)
    ss->buf[ss->offset] = buf[i];
  if (ss->offset > ss->endpos)
    ss->endpos = ss->offset;
  return size;
}

ssize_t read_ss(void *cookie, char *buf, size_t size) {
  auto *ss = reinterpret_cast<StringStream *>(cookie);
  ssize_t copysize = size;
  if (ss->offset + size > ss->endpos) {
    // You cannot copy more than what you have available.
    copysize = ss->endpos - ss->offset;
    if (copysize < 0)
      copysize = 0; // A seek could have moved offset past the endpos
  }
  for (size_t i = 0; i < size_t(copysize); ++i, ++ss->offset)
    buf[i] = ss->buf[ss->offset];
  return copysize;
}

int seek_ss(void *cookie, off_t *offset, int whence) {
  auto *ss = reinterpret_cast<StringStream *>(cookie);
  off_t new_offset;
  if (whence == SEEK_SET) {
    new_offset = *offset;
  } else if (whence == SEEK_CUR) {
    new_offset = *offset + ss->offset;
  } else if (whence == SEEK_END) {
    new_offset = *offset + ss->endpos;
  } else {
    libc_errno = EINVAL;
    return -1;
  }
  if (new_offset < 0 || size_t(new_offset) > ss->bufsize)
    return -1;
  ss->offset = new_offset;
  *offset = new_offset;
  return 0;
}

int close_ss(void *cookie) {
  auto *ss = reinterpret_cast<StringStream *>(cookie);
  free(ss->buf);
  ss->buf = nullptr;
  ss->bufsize = ss->endpos = ss->offset = 0;
  return 0;
}

constexpr cookie_io_functions_t STRING_STREAM_FUNCS = {&read_ss, &write_ss,
                                                       &seek_ss, &close_ss};

TEST_F(LlvmLibcFOpenCookieTest, ReadOnlyCookieTest) {
  constexpr char CONTENT[] = "Hello,readonly!";
  auto *ss = reinterpret_cast<StringStream *>(malloc(sizeof(StringStream)));
  ss->buf = reinterpret_cast<char *>(malloc(sizeof(CONTENT)));
  ss->bufsize = sizeof(CONTENT);
  ss->offset = 0;
  ss->endpos = ss->bufsize;
  for (size_t i = 0; i < sizeof(CONTENT); ++i)
    ss->buf[i] = CONTENT[i];

  ::FILE *f = LIBC_NAMESPACE::fopencookie(ss, "r", STRING_STREAM_FUNCS);
  ASSERT_TRUE(f != nullptr);
  char read_data[sizeof(CONTENT)];
  ASSERT_EQ(sizeof(CONTENT),
            LIBC_NAMESPACE::fread(read_data, 1, sizeof(CONTENT), f));
  ASSERT_STREQ(read_data, CONTENT);

  // Reading another time should trigger eof.
  ASSERT_NE(sizeof(CONTENT),
            LIBC_NAMESPACE::fread(read_data, 1, sizeof(CONTENT), f));
  ASSERT_NE(LIBC_NAMESPACE::feof(f), 0);

  ASSERT_EQ(0, LIBC_NAMESPACE::fseek(f, 0, SEEK_SET));
  // Should be an error to write.
  ASSERT_EQ(size_t(0), LIBC_NAMESPACE::fwrite(CONTENT, 1, sizeof(CONTENT), f));
  ASSERT_NE(LIBC_NAMESPACE::ferror(f), 0);
  ASSERT_ERRNO_FAILURE();

  LIBC_NAMESPACE::clearerr(f);
  ASSERT_EQ(LIBC_NAMESPACE::ferror(f), 0);

  ASSERT_EQ(0, LIBC_NAMESPACE::fclose(f));
  free(ss);
}

TEST_F(LlvmLibcFOpenCookieTest, WriteOnlyCookieTest) {
  size_t INIT_BUFSIZE = 32;
  auto *ss = reinterpret_cast<StringStream *>(malloc(sizeof(StringStream)));
  ss->buf = reinterpret_cast<char *>(malloc(INIT_BUFSIZE));
  ss->bufsize = INIT_BUFSIZE;
  ss->offset = 0;
  ss->endpos = 0;

  ::FILE *f = LIBC_NAMESPACE::fopencookie(ss, "w", STRING_STREAM_FUNCS);
  ASSERT_TRUE(f != nullptr);

  constexpr char WRITE_DATA[] = "Hello,writeonly!";
  ASSERT_EQ(sizeof(WRITE_DATA),
            LIBC_NAMESPACE::fwrite(WRITE_DATA, 1, sizeof(WRITE_DATA), f));
  // fflush(nullptr) flushes all open streams, including fopencookie streams.
  ASSERT_EQ(0, LIBC_NAMESPACE::fflush(nullptr));
  ASSERT_STREQ(WRITE_DATA, ss->buf);

  ASSERT_EQ(0, LIBC_NAMESPACE::fseek(f, 0, SEEK_SET));
  char read_data[sizeof(WRITE_DATA)];
  // Should be an error to read.
  ASSERT_EQ(size_t(0),
            LIBC_NAMESPACE::fread(read_data, 1, sizeof(WRITE_DATA), f));
  ASSERT_NE(LIBC_NAMESPACE::ferror(f), 0);
  ASSERT_ERRNO_EQ(EBADF);

  LIBC_NAMESPACE::clearerr(f);
  ASSERT_EQ(LIBC_NAMESPACE::ferror(f), 0);

  ASSERT_EQ(0, LIBC_NAMESPACE::fclose(f));
  free(ss);
}

TEST_F(LlvmLibcFOpenCookieTest, AppendOnlyCookieTest) {
  constexpr char INITIAL_CONTENT[] = "1234567890987654321";
  constexpr char WRITE_DATA[] = "append";
  auto *ss = reinterpret_cast<StringStream *>(malloc(sizeof(StringStream)));
  ss->buf = reinterpret_cast<char *>(malloc(sizeof(INITIAL_CONTENT)));
  ss->bufsize = sizeof(INITIAL_CONTENT);
  ss->offset = ss->bufsize; // We want to open the file in append mode.
  ss->endpos = ss->bufsize;
  for (size_t i = 0; i < sizeof(INITIAL_CONTENT); ++i)
    ss->buf[i] = INITIAL_CONTENT[i];

  ::FILE *f = LIBC_NAMESPACE::fopencookie(ss, "a", STRING_STREAM_FUNCS);
  ASSERT_TRUE(f != nullptr);

  constexpr size_t READ_SIZE = 5;
  char read_data[READ_SIZE];
  // This is not a readable file.
  ASSERT_EQ(LIBC_NAMESPACE::fread(read_data, 1, READ_SIZE, f), size_t(0));
  ASSERT_NE(LIBC_NAMESPACE::ferror(f), 0);
  ASSERT_ERRNO_FAILURE();

  LIBC_NAMESPACE::clearerr(f);
  ASSERT_EQ(LIBC_NAMESPACE::ferror(f), 0);

  ASSERT_EQ(LIBC_NAMESPACE::fwrite(WRITE_DATA, 1, sizeof(WRITE_DATA), f),
            sizeof(WRITE_DATA));
  EXPECT_EQ(LIBC_NAMESPACE::fflush(f), 0);
  EXPECT_EQ(ss->endpos, sizeof(WRITE_DATA) + sizeof(INITIAL_CONTENT));

  ASSERT_EQ(LIBC_NAMESPACE::fclose(f), 0);
  free(ss);
}

TEST_F(LlvmLibcFOpenCookieTest, ReadUpdateCookieTest) {
  const char INITIAL_CONTENT[] = "1234567890987654321";
  auto *ss = reinterpret_cast<StringStream *>(malloc(sizeof(StringStream)));
  ss->buf = reinterpret_cast<char *>(malloc(sizeof(INITIAL_CONTENT)));
  ss->bufsize = sizeof(INITIAL_CONTENT);
  ss->offset = 0;
  ss->endpos = ss->bufsize;
  for (size_t i = 0; i < sizeof(INITIAL_CONTENT); ++i)
    ss->buf[i] = INITIAL_CONTENT[i];

  ::FILE *f = LIBC_NAMESPACE::fopencookie(ss, "r+", STRING_STREAM_FUNCS);
  ASSERT_TRUE(f != nullptr);

  constexpr size_t READ_SIZE = sizeof(INITIAL_CONTENT) / 2;
  char read_data[READ_SIZE];
  ASSERT_EQ(READ_SIZE, LIBC_NAMESPACE::fread(read_data, 1, READ_SIZE, f));

  MemoryView src1(INITIAL_CONTENT, READ_SIZE), dst1(read_data, READ_SIZE);
  EXPECT_MEM_EQ(src1, dst1);

  ASSERT_EQ(LIBC_NAMESPACE::fseek(f, 0, SEEK_SET), 0);
  constexpr char WRITE_DATA[] = "hello, file";
  ASSERT_EQ(sizeof(WRITE_DATA),
            LIBC_NAMESPACE::fwrite(WRITE_DATA, 1, sizeof(WRITE_DATA), f));
  ASSERT_EQ(LIBC_NAMESPACE::fflush(f), 0);
  EXPECT_STREQ(ss->buf, WRITE_DATA);

  ASSERT_EQ(LIBC_NAMESPACE::fclose(f), 0);
  free(ss);
}

TEST_F(LlvmLibcFOpenCookieTest, WriteUpdateCookieTest) {
  constexpr char WRITE_DATA[] = "hello, file";
  auto *ss = reinterpret_cast<StringStream *>(malloc(sizeof(StringStream)));
  ss->buf = reinterpret_cast<char *>(malloc(sizeof(WRITE_DATA)));
  ss->bufsize = sizeof(WRITE_DATA);
  ss->offset = 0;
  ss->endpos = 0;

  ::FILE *f = LIBC_NAMESPACE::fopencookie(ss, "w+", STRING_STREAM_FUNCS);
  ASSERT_TRUE(f != nullptr);

  ASSERT_EQ(sizeof(WRITE_DATA),
            LIBC_NAMESPACE::fwrite(WRITE_DATA, 1, sizeof(WRITE_DATA), f));

  ASSERT_EQ(LIBC_NAMESPACE::fseek(f, 0, SEEK_SET), 0);

  char read_data[sizeof(WRITE_DATA)];
  ASSERT_EQ(LIBC_NAMESPACE::fread(read_data, 1, sizeof(read_data), f),
            sizeof(read_data));
  EXPECT_STREQ(read_data, WRITE_DATA);

  ASSERT_EQ(LIBC_NAMESPACE::fclose(f), 0);
  free(ss);
}

TEST_F(LlvmLibcFOpenCookieTest, FilenoFails) {
  auto *ss = reinterpret_cast<StringStream *>(malloc(sizeof(StringStream)));
  ss->buf = nullptr;
  ss->bufsize = ss->offset = ss->endpos = 0;

  ::FILE *f = LIBC_NAMESPACE::fopencookie(ss, "r", STRING_STREAM_FUNCS);
  ASSERT_TRUE(f != nullptr);

  // A cookie stream has no underlying file descriptor: POSIX requires
  // fileno() to fail with EBADF.
  ASSERT_EQ(LIBC_NAMESPACE::fileno(f), -1);
  ASSERT_ERRNO_EQ(EBADF);

  ASSERT_EQ(0, LIBC_NAMESPACE::fclose(f));
  free(ss);
}

ssize_t failing_read(void *, char *, size_t) { return -1; }

ssize_t failing_write(void *, const char *, size_t) { return -1; }

ssize_t zero_write(void *, const char *, size_t) { return 0; }

ssize_t oversize_read(void *, char *, size_t size) {
  return static_cast<ssize_t>(size + 1);
}

ssize_t oversize_write(void *, const char *, size_t size) {
  return static_cast<ssize_t>(size + 1);
}

int failing_seek(void *, off_t *, int) { return -1; }

static int failing_close(void *cookie) {
  if (cookie != nullptr)
    ++(*static_cast<int *>(cookie));
  return -1;
}

struct ChunkedWriter {
  char out[64] = {0};
  size_t len = 0;
  size_t max_chunk = 3;
  size_t max_total = sizeof(out);
  size_t calls = 0;
};

static ssize_t chunked_write(void *cookie, const char *buf, size_t size) {
  auto *w = static_cast<ChunkedWriter *>(cookie);
  ++w->calls;
  if (w->len >= w->max_total)
    return 0;
  size_t avail = w->max_total - w->len;
  size_t count = size < w->max_chunk ? size : w->max_chunk;
  if (count > avail)
    count = avail;
  for (size_t i = 0; i < count; ++i)
    w->out[w->len + i] = buf[i];
  w->len += count;
  return static_cast<ssize_t>(count);
}

TEST_F(LlvmLibcFOpenCookieTest, FailingCallbacksAreErrors) {
  constexpr cookie_io_functions_t FAILING_FUNCS = {
      &failing_read, &failing_write, &failing_seek, nullptr};

  ::FILE *f = LIBC_NAMESPACE::fopencookie(nullptr, "r", FAILING_FUNCS);
  ASSERT_TRUE(f != nullptr);
  char data[4];
  // A read of -1 is an error, not a count, so nothing is taken from the
  // buffer, now or on the next read.
  ASSERT_EQ(size_t(0), LIBC_NAMESPACE::fread(data, 1, sizeof(data), f));
  EXPECT_NE(LIBC_NAMESPACE::ferror(f), 0);
  ASSERT_ERRNO_EQ(EIO);
  LIBC_NAMESPACE::clearerr(f);
  ASSERT_EQ(size_t(0), LIBC_NAMESPACE::fread(data, 1, 1, f));
  EXPECT_NE(LIBC_NAMESPACE::ferror(f), 0);
  ASSERT_ERRNO_EQ(EIO);

  ASSERT_THAT(LIBC_NAMESPACE::fseek(f, 0, SEEK_SET), Fails(EIO));
  ASSERT_THAT(LIBC_NAMESPACE::fclose(f), Succeeds(0));

  f = LIBC_NAMESPACE::fopencookie(nullptr, "w", FAILING_FUNCS);
  ASSERT_TRUE(f != nullptr);
  ASSERT_EQ(sizeof(data), LIBC_NAMESPACE::fwrite(data, 1, sizeof(data), f));
  ASSERT_THAT(LIBC_NAMESPACE::fflush(f), Fails(EIO, EOF));
  EXPECT_NE(LIBC_NAMESPACE::ferror(f), 0);
  // Closing after a failed flush must still unlink and delete the stream so
  // subsequent fflush(nullptr) calls are unaffected.
  ASSERT_THAT(LIBC_NAMESPACE::fclose(f), Fails(EIO, EOF));
  ASSERT_THAT(LIBC_NAMESPACE::fflush(nullptr), Succeeds(0));

  constexpr cookie_io_functions_t NULL_FUNCS = {nullptr, nullptr, nullptr,
                                                nullptr};
  f = LIBC_NAMESPACE::fopencookie(nullptr, "r+", NULL_FUNCS);
  ASSERT_NE(f, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_null(
      [&] { (void)LIBC_NAMESPACE::fclose(f); });
  ASSERT_EQ(size_t(0), LIBC_NAMESPACE::fread(data, 1, sizeof(data), f));
  EXPECT_NE(LIBC_NAMESPACE::feof(f), 0);
  EXPECT_EQ(0, LIBC_NAMESPACE::ferror(f));
  ASSERT_THAT(LIBC_NAMESPACE::fseek(f, 0, SEEK_SET), Fails(ESPIPE));
  // Per fopencookie(3), a null write hook discards output without error.
  ASSERT_EQ(sizeof(data), LIBC_NAMESPACE::fwrite(data, 1, sizeof(data), f));
  ASSERT_THAT(LIBC_NAMESPACE::fflush(f), Succeeds(0));
  EXPECT_EQ(0, LIBC_NAMESPACE::ferror(f));
  close_null.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(f), Succeeds(0));

  int close_calls = 0;
  constexpr cookie_io_functions_t FAILING_CLOSE_FUNCS = {
      nullptr, nullptr, nullptr, &failing_close};
  f = LIBC_NAMESPACE::fopencookie(&close_calls, "r", FAILING_CLOSE_FUNCS);
  ASSERT_NE(f, nullptr);
  ASSERT_THAT(LIBC_NAMESPACE::fclose(f), Fails(EIO, EOF));
  EXPECT_EQ(1, close_calls);

  // Oversize callbacks (> requested size) are rejected as EIO.
  constexpr cookie_io_functions_t OVERSIZE_FUNCS = {
      &oversize_read, &oversize_write, nullptr, nullptr};
  f = LIBC_NAMESPACE::fopencookie(nullptr, "w+", OVERSIZE_FUNCS);
  ASSERT_NE(f, nullptr);
  ASSERT_EQ(size_t(0), LIBC_NAMESPACE::fread(data, 1, sizeof(data), f));
  EXPECT_NE(LIBC_NAMESPACE::ferror(f), 0);
  ASSERT_ERRNO_EQ(EIO);
  LIBC_NAMESPACE::clearerr(f);
  ASSERT_EQ(sizeof(data), LIBC_NAMESPACE::fwrite(data, 1, sizeof(data), f));
  ASSERT_THAT(LIBC_NAMESPACE::fflush(f), Fails(EIO, EOF));
  EXPECT_NE(LIBC_NAMESPACE::ferror(f), 0);
  ASSERT_THAT(LIBC_NAMESPACE::fclose(f), Fails(EIO, EOF));
}

TEST_F(LlvmLibcFOpenCookieTest, ChunkedAndZeroCookieWrite) {
  // Per fopencookie(3), partial positive writes must loop until all bytes are
  // consumed or the callback returns 0 (error).
  ChunkedWriter writer;
  constexpr cookie_io_functions_t CHUNKED_FUNCS = {nullptr, &chunked_write,
                                                   nullptr, nullptr};
  ::FILE *f = LIBC_NAMESPACE::fopencookie(&writer, "w", CHUNKED_FUNCS);
  ASSERT_NE(f, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_chunked(
      [&] { (void)LIBC_NAMESPACE::fclose(f); });

  constexpr char PAYLOAD[] = "0123456789";
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(PAYLOAD, 1, sizeof(PAYLOAD) - 1, f),
              Succeeds(sizeof(PAYLOAD) - 1));
  ASSERT_THAT(LIBC_NAMESPACE::fflush(f), Succeeds(0));
  EXPECT_EQ(writer.len, sizeof(PAYLOAD) - 1);
  EXPECT_GT(writer.calls, size_t(1));
  EXPECT_STREQ(writer.out, PAYLOAD);
  close_chunked.release();
  ASSERT_THAT(LIBC_NAMESPACE::fclose(f), Succeeds(0));

  // A chunked writer that hits capacity and returns 0 reports EIO.
  ChunkedWriter capped;
  capped.max_total = 5;
  f = LIBC_NAMESPACE::fopencookie(&capped, "w", CHUNKED_FUNCS);
  ASSERT_NE(f, nullptr);
  ASSERT_THAT(LIBC_NAMESPACE::fwrite(PAYLOAD, 1, sizeof(PAYLOAD) - 1, f),
              Succeeds(sizeof(PAYLOAD) - 1));
  ASSERT_THAT(LIBC_NAMESPACE::fflush(f), Fails(EIO, EOF));
  EXPECT_NE(LIBC_NAMESPACE::ferror(f), 0);
  EXPECT_EQ(capped.len, size_t(5));
  ASSERT_THAT(LIBC_NAMESPACE::fclose(f), Fails(EIO, EOF));

  // A write hook returning 0 immediately reports EIO on flush and close.
  constexpr cookie_io_functions_t ZERO_FUNCS = {nullptr, &zero_write, nullptr,
                                                nullptr};
  f = LIBC_NAMESPACE::fopencookie(nullptr, "w", ZERO_FUNCS);
  ASSERT_NE(f, nullptr);
  ASSERT_THAT(LIBC_NAMESPACE::fwrite("abc", 1, 3, f), Succeeds(size_t(3)));
  ASSERT_THAT(LIBC_NAMESPACE::fflush(f), Fails(EIO, EOF));
  EXPECT_NE(LIBC_NAMESPACE::ferror(f), 0);
  ASSERT_THAT(LIBC_NAMESPACE::fclose(f), Fails(EIO, EOF));
}

TEST_F(LlvmLibcFOpenCookieTest, InvalidMode) {
  constexpr cookie_io_functions_t NULL_FUNCS = {nullptr, nullptr, nullptr,
                                                nullptr};
  ::FILE *f = LIBC_NAMESPACE::fopencookie(nullptr, "invalid", NULL_FUNCS);
  ASSERT_ERRNO_EQ(EINVAL);
  ASSERT_EQ(f, nullptr);

  f = LIBC_NAMESPACE::fopencookie(nullptr, "", NULL_FUNCS);
  ASSERT_ERRNO_EQ(EINVAL);
  ASSERT_EQ(f, nullptr);
}

#if defined(LIBC_ADD_NULL_CHECKS)
TEST_F(LlvmLibcFOpenCookieTest, NullModeCrash) {
  constexpr cookie_io_functions_t NULL_FUNCS = {nullptr, nullptr, nullptr,
                                                nullptr};
  ASSERT_DEATH(
      [&] { LIBC_NAMESPACE::fopencookie(nullptr, nullptr, NULL_FUNCS); },
      WITH_SIGNAL(-1));
}
#endif
