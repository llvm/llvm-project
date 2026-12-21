//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for platform independent file class.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/stdio_macros.h"
#include "hdr/types/off_t.h"
#include "hdr/types/size_t.h"
#include "hdr/wchar_macros.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/CPP/new.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/File/file.h"
#include "src/__support/File/file_impl.h"
#include "src/__support/File/file_io_result.h"
#include "src/__support/File/file_mode.h"
#include "src/__support/alloc-checker.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/config.h"
#include "test/UnitTest/MemoryMatcher.h"
#include "test/UnitTest/Test.h"

using MemoryView = LIBC_NAMESPACE::testing::MemoryView;
using LIBC_NAMESPACE::Error;
using LIBC_NAMESPACE::ErrorOr;
using LIBC_NAMESPACE::FileIOResult;
using LIBC_NAMESPACE::FileMode;
using LIBC_NAMESPACE::cpp::scope_exit;

struct TestFilePlatform;
using TestFile = LIBC_NAMESPACE::FileImpl<TestFilePlatform>;
using TestCustomFile = LIBC_NAMESPACE::CustomFileImpl<TestFilePlatform>;

struct TestFilePlatform {
  using StreamBase = TestFile;
  static constexpr bool SUPPORTS_CUSTOM_STREAMS = true;

  static FileIOResult write(TestFile *f, const void *data, size_t len);
  static FileIOResult read(TestFile *f, void *data, size_t len);
  static ErrorOr<off_t> seek(TestFile *f, off_t offset, int whence);
  static int close_handle(TestFile *f);
  static void destroy(TestFile *f);
};

static_assert(sizeof(TestCustomFile) ==
              sizeof(TestFile) + sizeof(const TestFile::Ops *));

class StaticBufferFile : public TestFile {
  static constexpr size_t SIZE = 512;
  size_t pos = 0;
  char str[SIZE] = {0};
  size_t eof_marker = 0;
  bool write_append = false;
  size_t *write_calls = nullptr;
  size_t *read_calls = nullptr;
  size_t *seek_calls = nullptr;
  size_t *close_calls = nullptr;

  friend struct TestFilePlatform;

public:
  StaticBufferFile(char *buffer, size_t buflen, int bufmode, bool owned,
                   FileMode mode, size_t *writes = nullptr,
                   size_t *reads = nullptr, size_t *seeks = nullptr,
                   size_t *closes = nullptr, bool owned_file = true)
      : TestFile(reinterpret_cast<uint8_t *>(buffer), buflen, bufmode, owned,
                 mode, owned_file),
        write_append(mode.is_append()), write_calls(writes), read_calls(reads),
        seek_calls(seeks), close_calls(closes) {}

  size_t get_pos() const { return pos; }
  char *get_str() { return str; }

  void reset_and_fill(const char *data, size_t len) {
    size_t i = 0;
    for (; i < len && i < SIZE; ++i)
      str[i] = data[i];
    pos = 0;
    eof_marker = i;
  }
};

FileIOResult TestFilePlatform::write(TestFile *f, const void *data,
                                     size_t len) {
  auto *sf = static_cast<StaticBufferFile *>(f);
  if (sf->write_calls != nullptr)
    ++(*sf->write_calls);
  if (sf->write_append)
    sf->pos = sf->eof_marker;
  if (sf->pos >= StaticBufferFile::SIZE)
    return 0;
  size_t i = 0;
  for (; i < len && sf->pos < StaticBufferFile::SIZE; ++i, ++sf->pos)
    sf->str[sf->pos] = reinterpret_cast<const char *>(data)[i];
  if (sf->pos > sf->eof_marker)
    sf->eof_marker = sf->pos;
  return i;
}

FileIOResult TestFilePlatform::read(TestFile *f, void *data, size_t len) {
  auto *sf = static_cast<StaticBufferFile *>(f);
  if (sf->read_calls != nullptr)
    ++(*sf->read_calls);
  if (sf->pos >= sf->eof_marker)
    return 0;
  size_t avail = sf->eof_marker - sf->pos;
  size_t to_copy = len < avail ? len : avail;
  for (size_t i = 0; i < to_copy; ++i)
    reinterpret_cast<char *>(data)[i] = sf->str[sf->pos + i];
  sf->pos += to_copy;
  return to_copy;
}

ErrorOr<off_t> TestFilePlatform::seek(TestFile *f, off_t offset, int whence) {
  auto *sf = static_cast<StaticBufferFile *>(f);
  if (sf->seek_calls != nullptr)
    ++(*sf->seek_calls);
  if (whence == SEEK_SET)
    sf->pos = static_cast<size_t>(offset);
  else if (whence == SEEK_CUR) {
    off_t next = static_cast<off_t>(sf->pos) + offset;
    if (next < 0)
      return Error(EINVAL);
    sf->pos = static_cast<size_t>(next);
  } else if (whence == SEEK_END)
    sf->pos = static_cast<size_t>(sf->eof_marker + offset);
  else
    return Error(EINVAL);
  return static_cast<off_t>(sf->pos);
}

int TestFilePlatform::close_handle(TestFile *f) {
  auto *sf = static_cast<StaticBufferFile *>(f);
  if (sf->close_calls != nullptr)
    ++(*sf->close_calls);
  return 0;
}

void TestFilePlatform::destroy(TestFile *f) {
  delete static_cast<StaticBufferFile *>(f);
}

class StringFile : public TestCustomFile {
  static constexpr size_t SIZE = 512;
  size_t pos;
  char str[SIZE] = {0};
  size_t eof_marker;
  bool write_append;

  static FileIOResult str_read(TestFile *f, void *data, size_t len);
  static FileIOResult str_write(TestFile *f, const void *data, size_t len);
  static ErrorOr<off_t> str_seek(TestFile *f, off_t offset, int whence);
  static int str_close(TestFile *) { return 0; }
  static void str_destroy(TestFile *f) { delete static_cast<StringFile *>(f); }

  static constexpr TestFile::Ops STRING_FILE_OPS{
      &str_write, &str_read, &str_seek, &str_close, &str_destroy};

public:
  using TestFile::BufMode;
  using TestFile::get_bufmode;

  explicit StringFile(char *buffer, size_t buflen, int bufmode, bool owned,
                      FileMode mode)
      : TestCustomFile(&STRING_FILE_OPS, reinterpret_cast<uint8_t *>(buffer),
                       buflen, bufmode, owned, mode),
        pos(0), eof_marker(0), write_append(false) {
    if (mode.is_append())
      write_append = true;
  }

  void reset() { pos = 0; }
  size_t get_pos() const { return pos; }
  char *get_str() { return str; }

  // Use this method to prefill the file.
  void reset_and_fill(const char *data, size_t len) {
    size_t i;
    for (i = 0; i < len && i < SIZE; ++i) {
      str[i] = data[i];
    }
    pos = 0;
    eof_marker = i;
  }
};

FileIOResult StringFile::str_read(TestFile *f, void *data, size_t len) {
  StringFile *sf = static_cast<StringFile *>(f);
  if (sf->pos >= sf->eof_marker)
    return 0;
  size_t i = 0;
  for (i = 0; i < len; ++i)
    reinterpret_cast<char *>(data)[i] = sf->str[sf->pos + i];
  sf->pos += i;
  return i;
}

FileIOResult StringFile::str_write(TestFile *f, const void *data, size_t len) {
  StringFile *sf = static_cast<StringFile *>(f);
  if (sf->write_append)
    sf->pos = sf->eof_marker;
  if (sf->pos >= SIZE)
    return 0;
  size_t i = 0;
  for (i = 0; i < len && sf->pos < SIZE; ++i, ++sf->pos)
    sf->str[sf->pos] = reinterpret_cast<const char *>(data)[i];
  // Move the eof marker if the data was written beyond the current eof marker.
  if (sf->pos > sf->eof_marker)
    sf->eof_marker = sf->pos;
  return i;
}

ErrorOr<off_t> StringFile::str_seek(TestFile *f, off_t offset, int whence) {
  StringFile *sf = static_cast<StringFile *>(f);
  if (whence == SEEK_SET)
    sf->pos = static_cast<size_t>(offset);
  else if (whence == SEEK_CUR)
    sf->pos += offset;
  else if (whence == SEEK_END)
    sf->pos = static_cast<size_t>(SIZE + offset);
  return sf->pos;
}

StringFile *new_string_file(char *buffer, size_t buflen, int bufmode,
                            bool owned, const char *mode) {
  LIBC_NAMESPACE::AllocChecker ac;
  const FileMode file_mode(mode);
  // We will just assume the allocation succeeds. We cannot test anything
  // otherwise.
  return new (ac) StringFile(buffer, buflen, bufmode, owned, file_mode);
}

TEST(LlvmLibcFileTest, WriteOnly) {
  const char data[] = "hello, file";
  constexpr size_t FILE_BUFFER_SIZE = sizeof(data) * 3 / 2;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w");

  ASSERT_EQ(sizeof(data), f->write(data, sizeof(data)).value);
  EXPECT_EQ(f->get_pos(), size_t(0)); // Data is buffered in the file stream
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(f->get_pos(), sizeof(data)); // Data should now be available
  EXPECT_STREQ(f->get_str(), data);

  f->reset();
  ASSERT_EQ(f->get_pos(), size_t(0));
  ASSERT_EQ(sizeof(data), f->write(data, sizeof(data)).value);
  EXPECT_EQ(f->get_pos(), size_t(0)); // Data is buffered in the file stream
  // The second write should trigger a buffer flush.
  ASSERT_EQ(sizeof(data), f->write(data, sizeof(data)).value);
  EXPECT_GE(f->get_pos(), size_t(0));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(f->get_pos(), 2 * sizeof(data));
  MemoryView src1("hello, file\0hello, file", sizeof(data) * 2),
      dst1(f->get_str(), sizeof(data) * 2);
  EXPECT_MEM_EQ(src1, dst1);

  char read_data[sizeof(data)];
  {
    // This is not a readable file.
    auto result = f->read(read_data, sizeof(data));
    EXPECT_EQ(result.value, size_t(0));
    EXPECT_TRUE(f->error());
    EXPECT_TRUE(result.has_error());
  }

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, WriteLineBuffered) {
  const char data[] = "hello\n file";
  constexpr size_t FILE_BUFFER_SIZE = sizeof(data) * 3 / 2;

  char file_buffer_line[FILE_BUFFER_SIZE];
  char file_buffer_full[FILE_BUFFER_SIZE];

  StringFile *f_line =
      new_string_file(file_buffer_line, FILE_BUFFER_SIZE, _IOLBF, false, "w");
  // We also initialize a fully buffered file we'll do the same writes to for
  // comparison.
  StringFile *f_full =
      new_string_file(file_buffer_full, FILE_BUFFER_SIZE, _IOFBF, false, "w");

  ASSERT_EQ(sizeof(data), f_line->write(data, sizeof(data)).value);
  ASSERT_EQ(sizeof(data), f_full->write(data, sizeof(data)).value);

  EXPECT_EQ(f_line->get_pos(), size_t(6)); // buffer after the newline
  EXPECT_EQ(f_full->get_pos(), size_t(0)); // buffer all of data

  MemoryView src1("hello\n", 6), dst1(f_line->get_str(), 6);
  EXPECT_MEM_EQ(src1, dst1);

  // We can't check the data in f_full, since no data has been written.

  const char data2[] = "longer for an \n overflow";

  ASSERT_EQ(sizeof(data2), f_line->write(data2, sizeof(data2)).value);
  // The line buffer's initial contents should be " file\0"
  // Writing data2 should write up until the newline, even though that doesn't
  // all fit in the buffer.

  ASSERT_EQ(sizeof(data2), f_full->write(data2, sizeof(data2)).value);
  // The full buffer's initial contents should be "hello\n file\0"
  // Writing data2 should cause a flush of the buffer, as well as the remainder
  // to be written directly since it doesn't fit in the buffer.

  EXPECT_EQ(f_line->get_pos(), size_t(27));
  EXPECT_EQ(f_full->get_pos(), sizeof(data) + sizeof(data2));

  MemoryView src2("hello\n file\0longer for an \n", 27),
      dst2(f_line->get_str(), 27);
  EXPECT_MEM_EQ(src2, dst2);

  MemoryView src3("hello\n file\0longer for an \n overflow", 37),
      dst_full_final(f_full->get_str(), 37);
  EXPECT_MEM_EQ(src3, dst_full_final);

  ASSERT_EQ(f_line->flush(), 0);
  ASSERT_EQ(f_full->flush(), 0);

  EXPECT_EQ(f_line->get_pos(), sizeof(data) + sizeof(data2));
  MemoryView dst_line_final(f_line->get_str(), 37);
  EXPECT_MEM_EQ(src3, dst_line_final);
  EXPECT_MEM_EQ(src3, dst_full_final);

  ASSERT_EQ(f_line->close(), 0);
  ASSERT_EQ(f_full->close(), 0);
}

TEST(LlvmLibcFileTest, WriteUnbuffered) {
  const char data[] = "written immediately";
  constexpr size_t FILE_BUFFER_SIZE = sizeof(data) + 1;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IONBF, false, "w");

  ASSERT_EQ(sizeof(data), f->write(data, sizeof(data)).value);
  EXPECT_EQ(f->get_pos(),
            sizeof(data)); // no buffering means this is written immediately.
  EXPECT_STREQ(f->get_str(), data);

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, ReadOnly) {
  const char initial_content[] = "1234567890987654321";
  constexpr size_t FILE_BUFFER_SIZE = sizeof(initial_content);
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "r");
  f->reset_and_fill(initial_content, sizeof(initial_content));

  constexpr size_t READ_SIZE = sizeof(initial_content) / 2;
  char read_data[READ_SIZE];
  ASSERT_EQ(READ_SIZE, f->read(read_data, READ_SIZE).value);
  EXPECT_FALSE(f->iseof());
  // Reading less than file buffer worth will still read one
  // full buffer worth of data.
  EXPECT_STREQ(file_buffer, initial_content);
  EXPECT_STREQ(file_buffer, f->get_str());
  EXPECT_EQ(FILE_BUFFER_SIZE, f->get_pos());
  // The read data should match what was supposed to be read anyway.
  MemoryView src1(initial_content, READ_SIZE), dst1(read_data, READ_SIZE);
  EXPECT_MEM_EQ(src1, dst1);

  // Reading another buffer worth should read out everything in
  // the file.
  ASSERT_EQ(READ_SIZE, f->read(read_data, READ_SIZE).value);
  EXPECT_FALSE(f->iseof());
  MemoryView src2(initial_content + READ_SIZE, READ_SIZE),
      dst2(read_data, READ_SIZE);
  EXPECT_MEM_EQ(src2, dst2);

  // Another read should trigger an EOF.
  ASSERT_GT(READ_SIZE, f->read(read_data, READ_SIZE).value);
  EXPECT_TRUE(f->iseof());

  // Reset the pos to the beginning of the file which should allow
  // reading again.
  for (size_t i = 0; i < READ_SIZE; ++i)
    read_data[i] = 0;
  f->seek(0, SEEK_SET);
  ASSERT_EQ(READ_SIZE, f->read(read_data, READ_SIZE).value);
  MemoryView src3(initial_content, READ_SIZE), dst3(read_data, READ_SIZE);
  EXPECT_MEM_EQ(src3, dst3);

  {
    // This is not a writable file.
    auto result = f->write(initial_content, sizeof(initial_content));
    EXPECT_EQ(result.value, size_t(0));
    EXPECT_TRUE(f->error());
    EXPECT_TRUE(result.has_error());
  }

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, ReadSeekCurAndRead) {
  const char initial_content[] = "1234567890987654321";
  constexpr size_t FILE_BUFFER_SIZE = sizeof(initial_content);
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "r");
  f->reset_and_fill(initial_content, sizeof(initial_content));

  constexpr size_t READ_SIZE = 5;
  char data[READ_SIZE];
  data[READ_SIZE - 1] = '\0';
  ASSERT_EQ(f->read(data, READ_SIZE - 1).value, READ_SIZE - 1);
  ASSERT_STREQ(data, "1234");
  ASSERT_EQ(f->seek(5, SEEK_CUR).value(), 0);
  ASSERT_EQ(f->read(data, READ_SIZE - 1).value, READ_SIZE - 1);
  ASSERT_STREQ(data, "0987");
  ASSERT_EQ(f->seek(-5, SEEK_CUR).value(), 0);
  ASSERT_EQ(f->read(data, READ_SIZE - 1).value, READ_SIZE - 1);
  ASSERT_STREQ(data, "9098");
  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, AppendOnly) {
  const char initial_content[] = "1234567890987654321";
  const char write_data[] = "append";
  constexpr size_t FILE_BUFFER_SIZE = sizeof(write_data) * 3 / 2;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "a");
  f->reset_and_fill(initial_content, sizeof(initial_content));

  constexpr size_t READ_SIZE = 5;
  char read_data[READ_SIZE];

  {
    // This is not a readable file.
    auto result = f->read(read_data, READ_SIZE);
    EXPECT_EQ(result.value, size_t(0));
    EXPECT_TRUE(f->error());
    EXPECT_TRUE(result.has_error());
  }

  // Write should succeed but will be buffered in the file stream.
  ASSERT_EQ(f->write(write_data, sizeof(write_data)).value, sizeof(write_data));
  EXPECT_EQ(f->get_pos(), size_t(0));
  // Flushing will write to the file.
  EXPECT_EQ(f->flush(), int(0));
  EXPECT_EQ(f->get_pos(), sizeof(write_data) + sizeof(initial_content));

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, WriteUpdate) {
  const char data[] = "hello, file";
  constexpr size_t FILE_BUFFER_SIZE = sizeof(data) * 3 / 2;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w+");

  ASSERT_EQ(sizeof(data), f->write(data, sizeof(data)).value);
  EXPECT_EQ(f->get_pos(), size_t(0)); // Data is buffered in the file stream

  ASSERT_EQ(f->seek(0, SEEK_SET).value(), 0);

  // Seek flushes the stream buffer so we can read the previously written data.
  char read_data[sizeof(data)];
  ASSERT_EQ(f->read(read_data, sizeof(data)).value, sizeof(data));
  EXPECT_STREQ(read_data, data);

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, ReadUpdate) {
  const char initial_content[] = "1234567890987654321";
  constexpr size_t FILE_BUFFER_SIZE = sizeof(initial_content);
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "r+");
  f->reset_and_fill(initial_content, sizeof(initial_content));

  constexpr size_t READ_SIZE = sizeof(initial_content) / 2;
  char read_data[READ_SIZE];
  ASSERT_EQ(READ_SIZE, f->read(read_data, READ_SIZE).value);
  EXPECT_FALSE(f->iseof());
  // Reading less than file buffer worth will still read one
  // full buffer worth of data.
  EXPECT_STREQ(file_buffer, initial_content);
  EXPECT_STREQ(file_buffer, f->get_str());
  EXPECT_EQ(FILE_BUFFER_SIZE, f->get_pos());
  // The read data should match what was supposed to be read anyway.
  MemoryView src1(initial_content, READ_SIZE), dst1(read_data, READ_SIZE);
  EXPECT_MEM_EQ(src1, dst1);

  ASSERT_EQ(f->seek(0, SEEK_SET).value(), 0);
  const char write_data[] = "hello, file";
  ASSERT_EQ(sizeof(write_data), f->write(write_data, sizeof(write_data)).value);
  EXPECT_STREQ(file_buffer, write_data);
  ASSERT_EQ(f->flush(), 0);
  MemoryView dst2(f->get_str(), sizeof(write_data)),
      src2(write_data, sizeof(write_data));
  EXPECT_MEM_EQ(src2, dst2);

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, AppendUpdate) {
  const char initial_content[] = "1234567890987654321";
  const char data[] = "hello, file";
  constexpr size_t FILE_BUFFER_SIZE = sizeof(data) * 3 / 2;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "a+");
  f->reset_and_fill(initial_content, sizeof(initial_content));

  ASSERT_EQ(sizeof(data), f->write(data, sizeof(data)).value);
  EXPECT_EQ(f->get_pos(), size_t(0)); // Data is buffered in the file stream
  ASSERT_EQ(f->flush(), 0);
  // The flush should write |data| to the endof the file.
  EXPECT_EQ(f->get_pos(), sizeof(data) + sizeof(initial_content));

  ASSERT_EQ(f->seek(0, SEEK_SET).value(), 0);
  // Seeking to the beginning of the file should not affect the place
  // where write happens.
  ASSERT_EQ(sizeof(data), f->write(data, sizeof(data)).value);
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(f->get_pos(), sizeof(data) * 2 + sizeof(initial_content));
  MemoryView src1(initial_content, sizeof(initial_content)),
      dst1(f->get_str(), sizeof(initial_content));
  EXPECT_MEM_EQ(src1, dst1);
  MemoryView src2(data, sizeof(data)),
      dst2(f->get_str() + sizeof(initial_content), sizeof(data));
  EXPECT_MEM_EQ(src2, dst2);
  MemoryView src3(data, sizeof(data)),
      dst3(f->get_str() + sizeof(initial_content) + sizeof(data), sizeof(data));
  EXPECT_MEM_EQ(src3, dst3);

  // Reads can happen from any point.
  ASSERT_EQ(f->seek(0, SEEK_SET).value(), 0);
  constexpr size_t READ_SIZE = 10;
  char read_data[READ_SIZE];
  ASSERT_EQ(READ_SIZE, f->read(read_data, READ_SIZE).value);
  MemoryView src4(initial_content, READ_SIZE), dst4(read_data, READ_SIZE);
  EXPECT_MEM_EQ(src4, dst4);

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, SmallBuffer) {
  const char WRITE_DATA[] = "small buffer";
  constexpr size_t WRITE_SIZE = sizeof(WRITE_DATA);
  constexpr size_t FILE_BUFFER_SIZE = sizeof(WRITE_DATA) / 2 - 1;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w");

  ASSERT_EQ(WRITE_SIZE, f->write(WRITE_DATA, WRITE_SIZE).value);
  // Since data much larger than the buffer is being written, all of it should
  // be available in the file without a flush operation.
  EXPECT_EQ(f->get_pos(), sizeof(WRITE_DATA));
  ASSERT_STREQ(f->get_str(), WRITE_DATA);

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, ZeroLengthBuffer) {
  const char WRITE_DATA[] = "small buffer";
  constexpr size_t WRITE_SIZE = sizeof(WRITE_DATA);
  StringFile *f_fbf = new_string_file(nullptr, 0, _IOFBF, true, "w");
  StringFile *f_lbf = new_string_file(nullptr, 0, _IOLBF, true, "w");
  StringFile *f_nbf = new_string_file(nullptr, 0, _IONBF, true, "w");

  ASSERT_EQ(WRITE_SIZE, f_fbf->write(WRITE_DATA, WRITE_SIZE).value);
  ASSERT_EQ(WRITE_SIZE, f_lbf->write(WRITE_DATA, WRITE_SIZE).value);
  ASSERT_EQ(WRITE_SIZE, f_nbf->write(WRITE_DATA, WRITE_SIZE).value);
  // Since there is no buffer space, all of the written data should
  // be available in the file without a flush operation.
  EXPECT_EQ(f_fbf->get_pos(), sizeof(WRITE_DATA));
  EXPECT_EQ(f_lbf->get_pos(), sizeof(WRITE_DATA));
  EXPECT_EQ(f_nbf->get_pos(), sizeof(WRITE_DATA));
  ASSERT_STREQ(f_fbf->get_str(), WRITE_DATA);
  ASSERT_STREQ(f_lbf->get_str(), WRITE_DATA);
  ASSERT_STREQ(f_nbf->get_str(), WRITE_DATA);

  ASSERT_EQ(f_fbf->close(), 0);
  ASSERT_EQ(f_lbf->close(), 0);
  ASSERT_EQ(f_nbf->close(), 0);
}

TEST(LlvmLibcFileTest, WriteNothing) {
  const char WRITE_DATA[] = "";
  constexpr size_t WRITE_SIZE = 0;
  constexpr size_t FILE_BUFFER_SIZE = 5;
  char file_buffer_fbf[FILE_BUFFER_SIZE];
  char file_buffer_lbf[FILE_BUFFER_SIZE];
  char file_buffer_nbf[FILE_BUFFER_SIZE];
  StringFile *f_fbf =
      new_string_file(file_buffer_fbf, FILE_BUFFER_SIZE, _IOFBF, false, "w");
  StringFile *f_lbf =
      new_string_file(file_buffer_lbf, FILE_BUFFER_SIZE, _IOLBF, false, "w");
  StringFile *f_nbf =
      new_string_file(file_buffer_nbf, FILE_BUFFER_SIZE, _IONBF, false, "w");

  ASSERT_EQ(WRITE_SIZE, f_fbf->write(WRITE_DATA, WRITE_SIZE).value);
  ASSERT_EQ(WRITE_SIZE, f_lbf->write(WRITE_DATA, WRITE_SIZE).value);
  ASSERT_EQ(WRITE_SIZE, f_nbf->write(WRITE_DATA, WRITE_SIZE).value);

  ASSERT_FALSE(f_fbf->error_unlocked());
  ASSERT_FALSE(f_lbf->error_unlocked());
  ASSERT_FALSE(f_nbf->error_unlocked());

  ASSERT_EQ(f_fbf->close(), 0);
  ASSERT_EQ(f_lbf->close(), 0);
  ASSERT_EQ(f_nbf->close(), 0);
}

TEST(LlvmLibcFileTest, WriteSplit) {
  constexpr size_t FILE_BUFFER_SIZE = 8;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w");

  static constexpr size_t AVAIL = 12;
  f->seek(-static_cast<off_t>(AVAIL), SEEK_END);

  const char data[] = "hello";
  ASSERT_EQ(sizeof(data) - 1, f->write(data, sizeof(data) - 1).value);

  const char data2[] = " extra data";
  static constexpr size_t WR_EXPECTED = AVAIL - (sizeof(data) - 1);
  ASSERT_EQ(WR_EXPECTED, f->write(data2, sizeof(data2) - 1).value);
  EXPECT_TRUE(f->error());
  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, WideCharOrientation) {
  constexpr size_t FILE_BUFFER_SIZE = 512;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w+");

  f->write(L"A", 1);

  auto write_res = f->write("B", 1);
  EXPECT_EQ(write_res.value, size_t(0));
  EXPECT_TRUE(f->error());

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, ByteCharOrientation) {
  constexpr size_t FILE_BUFFER_SIZE = 512;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w+");

  f->write("A", 1);

  auto write_res = f->write(L"B", 1);
  EXPECT_EQ(write_res.value, size_t(0));
  EXPECT_TRUE(f->error());

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, Ungetwc) {
  constexpr size_t FILE_BUFFER_SIZE = 512;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w+");

  f->write(L"A", 1);
  f->flush();
  f->seek(0, SEEK_SET);

  wchar_t ws_out[2];
  auto read_res = f->read(ws_out, 1);
  ASSERT_EQ(read_res.value, size_t(1));
  EXPECT_EQ(static_cast<uint32_t>(ws_out[0]), static_cast<uint32_t>(L'A'));

  auto unget_res = f->ungetwc(L'B');
  ASSERT_TRUE(unget_res.has_value());
  EXPECT_EQ(static_cast<uint32_t>(unget_res.value()),
            static_cast<uint32_t>(L'B'));
  auto read_res2 = f->read(ws_out, 1);

  ASSERT_EQ(read_res2.value, size_t(1));
  EXPECT_EQ(static_cast<uint32_t>(ws_out[0]), static_cast<uint32_t>(L'B'));

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, WideStringIO) {
  constexpr size_t FILE_BUFFER_SIZE = 100;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w+");
  ASSERT_FALSE(f == nullptr);

  const wchar_t *ws = L"Hello, World!";
  size_t len = 13;

  auto write_res = f->write(ws, len);
  ASSERT_FALSE(write_res.has_error());
  EXPECT_EQ(write_res.value, len);

  ASSERT_EQ(f->flush(), 0); // Ensure everything is written to StringFile

  ASSERT_EQ(f->seek(0, SEEK_SET).value(), 0);

  wchar_t read_buf[20];
  auto read_res = f->read(read_buf, len);
  ASSERT_FALSE(read_res.has_error());
  EXPECT_EQ(read_res.value, len);

  for (size_t i = 0; i < len; ++i) {
    EXPECT_EQ(static_cast<uint32_t>(read_buf[i]), static_cast<uint32_t>(ws[i]));
  }

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, TrySetOrientation) {
  constexpr size_t FILE_BUFFER_SIZE = 100;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "r+");
  ASSERT_FALSE(f == nullptr);

  EXPECT_EQ(static_cast<uint32_t>(f->get_orientation()),
            static_cast<uint32_t>(TestFile::Orientation::UNORIENTED));

  EXPECT_EQ(static_cast<uint32_t>(
                f->try_set_orientation(TestFile::Orientation::WIDE)),
            static_cast<uint32_t>(TestFile::Orientation::WIDE));
  EXPECT_EQ(static_cast<uint32_t>(f->get_orientation()),
            static_cast<uint32_t>(TestFile::Orientation::WIDE));

  EXPECT_EQ(
      static_cast<uint32_t>(
          f->try_set_orientation(TestFile::Orientation::BYTE)),
      static_cast<uint32_t>(TestFile::Orientation::WIDE)); // Cannot change
  EXPECT_EQ(static_cast<uint32_t>(f->get_orientation()),
            static_cast<uint32_t>(TestFile::Orientation::WIDE));

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, UngetwcMultiByte) {
  constexpr size_t FILE_BUFFER_SIZE = 512;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w+");

  f->write(L"€", 1);
  f->flush();
  f->seek(0, SEEK_SET);

  wchar_t ws_out[2];
  auto read_res = f->read(ws_out, 1);
  ASSERT_EQ(read_res.value, size_t(1));
  EXPECT_EQ(static_cast<uint32_t>(ws_out[0]), static_cast<uint32_t>(L'€'));

  auto unget_res = f->ungetwc(L'¢');
  ASSERT_TRUE(unget_res.has_value());
  EXPECT_EQ(static_cast<uint32_t>(unget_res.value()),
            static_cast<uint32_t>(L'¢'));

  auto read_res2 = f->read(ws_out, 1);
  ASSERT_EQ(read_res2.value, size_t(1));
  EXPECT_EQ(static_cast<uint32_t>(ws_out[0]), static_cast<uint32_t>(L'¢'));

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, UngetwcUnbufferedMultiByte) {
  StringFile *f = new_string_file(nullptr, 0, _IONBF, true, "w+");
  ASSERT_FALSE(f == nullptr);

  f->write(L"€", 1);
  f->seek(0, SEEK_SET);

  wchar_t ws_out[2];
  auto read_res = f->read(ws_out, 1);
  ASSERT_EQ(read_res.value, size_t(1));
  EXPECT_EQ(static_cast<uint32_t>(ws_out[0]), static_cast<uint32_t>(L'€'));

  auto unget_res = f->ungetwc(L'¢');
  ASSERT_TRUE(unget_res.has_value());
  EXPECT_EQ(static_cast<uint32_t>(unget_res.value()),
            static_cast<uint32_t>(L'¢'));

  auto read_res2 = f->read(ws_out, 1);
  ASSERT_EQ(read_res2.value, size_t(1));
  EXPECT_EQ(static_cast<uint32_t>(ws_out[0]), static_cast<uint32_t>(L'¢'));

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, WideStringIO_Multibyte) {
  constexpr size_t FILE_BUFFER_SIZE = 100;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w+");
  ASSERT_FALSE(f == nullptr);

  const wchar_t *ws = L"Hello € World!";
  size_t len = 14;

  auto write_res = f->write(ws, len);
  ASSERT_FALSE(write_res.has_error());
  EXPECT_EQ(write_res.value, len);

  ASSERT_EQ(f->flush(), 0);

  ASSERT_EQ(f->seek(0, SEEK_SET).value(), 0);

  wchar_t read_buf[20];
  auto read_res = f->read(read_buf, len);
  ASSERT_FALSE(read_res.has_error());
  EXPECT_EQ(read_res.value, len);

  for (size_t i = 0; i < len; ++i) {
    EXPECT_EQ(static_cast<uint32_t>(read_buf[i]), static_cast<uint32_t>(ws[i]));
  }

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, SeekResetsMbstate) {
  constexpr size_t FILE_BUFFER_SIZE = 100;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "r+");
  ASSERT_FALSE(f == nullptr);

  f->reset_and_fill("\xE2\x82", 2);

  wchar_t ws_out[1];
  auto read_res = f->read(ws_out, 1);
  EXPECT_EQ(read_res.value, size_t(0));
  EXPECT_TRUE(f->error());

  f->reset_and_fill("A", 1);
  f->seek(0, SEEK_SET);
  f->clearerr();

  auto read_res2 = f->read(ws_out, 1);
  EXPECT_EQ(read_res2.value, size_t(1));
  EXPECT_EQ(static_cast<uint32_t>(ws_out[0]), static_cast<uint32_t>(L'A'));

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, ReadWideNotStopAtNewline) {
  constexpr size_t FILE_BUFFER_SIZE = 100;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "w+");
  ASSERT_FALSE(f == nullptr);

  const wchar_t *ws = L"Hello\nWorld!";
  size_t len = 12;

  auto write_res = f->write(ws, len);
  ASSERT_FALSE(write_res.has_error());
  EXPECT_EQ(write_res.value, len);

  ASSERT_EQ(f->flush(), 0);
  ASSERT_EQ(f->seek(0, SEEK_SET).value(), 0);

  wchar_t read_buf[20];
  auto read_res = f->read(read_buf, len);
  ASSERT_FALSE(read_res.has_error());
  // Should NOT stop at newline, so should read all 12 characters.
  EXPECT_EQ(read_res.value, len);
  EXPECT_EQ(static_cast<uint32_t>(read_buf[5]), static_cast<uint32_t>(L'\n'));
  EXPECT_EQ(static_cast<uint32_t>(read_buf[11]), static_cast<uint32_t>(L'!'));

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, UngetwcWEOF) {
  constexpr size_t FILE_BUFFER_SIZE = 100;
  char file_buffer[FILE_BUFFER_SIZE];
  StringFile *f =
      new_string_file(file_buffer, FILE_BUFFER_SIZE, _IOFBF, false, "r+");
  ASSERT_FALSE(f == nullptr);

  EXPECT_EQ(static_cast<uint32_t>(f->get_orientation()),
            static_cast<uint32_t>(TestFile::Orientation::UNORIENTED));

  auto unget_res = f->ungetwc(WEOF);
  ASSERT_TRUE(unget_res.has_value());
  EXPECT_EQ(static_cast<uint32_t>(unget_res.value()),
            static_cast<uint32_t>(WEOF));

  EXPECT_EQ(static_cast<uint32_t>(f->get_orientation()),
            static_cast<uint32_t>(TestFile::Orientation::UNORIENTED));

  ASSERT_EQ(f->close(), 0);
}

// A CustomFileImpl subclass with a write callback that simulates short writes.
// This models the behavior of write(2) on pipes, sockets, or FIFOs where
// the kernel may write fewer bytes than requested.
class ShortWriteFile : public TestCustomFile {
  static constexpr size_t SIZE = 512;
  size_t pos;
  char str[SIZE] = {0};
  size_t max_write;

  static FileIOResult short_write(TestFile *f, const void *data, size_t len) {
    ShortWriteFile *sf = static_cast<ShortWriteFile *>(f);
    // Simulate a short write: write at most max_write bytes per call.
    size_t to_write = len < sf->max_write ? len : sf->max_write;
    for (size_t i = 0; i < to_write && sf->pos < SIZE; ++i, ++sf->pos)
      sf->str[sf->pos] = reinterpret_cast<const char *>(data)[i];
    return to_write;
  }

  static FileIOResult short_read(TestFile *f, void *data, size_t len) {
    ShortWriteFile *sf = static_cast<ShortWriteFile *>(f);
    size_t i = 0;
    for (i = 0; i < len && sf->pos < SIZE; ++i)
      reinterpret_cast<char *>(data)[i] = sf->str[sf->pos + i];
    sf->pos += i;
    return i;
  }

  static ErrorOr<off_t> short_seek(TestFile *f, off_t offset, int whence) {
    ShortWriteFile *sf = static_cast<ShortWriteFile *>(f);
    if (whence == SEEK_SET)
      sf->pos = static_cast<size_t>(offset);
    else if (whence == SEEK_CUR)
      sf->pos += offset;
    else if (whence == SEEK_END)
      sf->pos = static_cast<size_t>(SIZE + offset);
    return sf->pos;
  }

  static int short_close(TestFile *) { return 0; }
  static void short_destroy(TestFile *f) {
    delete static_cast<ShortWriteFile *>(f);
  }

  static constexpr TestFile::Ops SHORT_WRITE_OPS{
      &short_write, &short_read, &short_seek, &short_close, &short_destroy};

public:
  explicit ShortWriteFile(char *buffer, size_t buflen, int bufmode, bool owned,
                          FileMode mode, size_t max_write_bytes)
      : TestCustomFile(&SHORT_WRITE_OPS, reinterpret_cast<uint8_t *>(buffer),
                       buflen, bufmode, owned, mode),
        pos(0), max_write(max_write_bytes) {}

  void reset() { pos = 0; }
  size_t get_pos() const { return pos; }
  char *get_str() { return str; }
};

// Verify that a short platform_write of a multi-byte UTF-8 character is
// detected and reported as a failure. POSIX write(2) may perform short
// writes on pipes, sockets, and FIFOs, so a 3-byte character could have
// only 2 bytes accepted by the kernel.
TEST(LlvmLibcFileTest, PartialWideCharWriteDetected) {
  LIBC_NAMESPACE::AllocChecker ac;
  // Unbuffered so writes go directly to platform_write, limited to 2 bytes.
  ShortWriteFile *f =
      new (ac) ShortWriteFile(nullptr, 0, _IONBF, true, FileMode("w"),
                              /*max_write_bytes=*/2);
  ASSERT_FALSE(f == nullptr);

  // € (U+20AC) encodes to 3 UTF-8 bytes: 0xE2 0x82 0xAC.
  // With max_write=2, only 2 of the 3 bytes will be accepted.
  const wchar_t euro = L'€';
  auto result = f->write(&euro, 1);

  // The incomplete character must not be counted as written.
  EXPECT_TRUE(result.has_error());
  EXPECT_EQ(result.value, size_t(0));

  // The error indicator on the stream should be set.
  EXPECT_TRUE(f->error());

  ASSERT_EQ(f->close(), 0);
}

TEST(LlvmLibcFileTest, FileLockRAII) {
  StringFile *f = new_string_file(nullptr, 0, _IONBF, false, "w+");
  ASSERT_FALSE(f == nullptr);

  {
    TestFile::FileLock lock(f);
    ASSERT_EQ(f->write_unlocked("abc", 3).value, size_t(3));
  }

  // After FileLock is destroyed, operations under lock still acquire and
  // release cleanly.
  ASSERT_EQ(f->write("def", 3).value, size_t(3));
  ASSERT_EQ(f->close(), 0);
}

class ShortReadFile : public TestCustomFile {
  const char *src;
  size_t src_len;
  size_t pos;
  size_t max_read;

  static FileIOResult short_write(TestFile *, const void *, size_t) {
    return 0;
  }

  static FileIOResult short_read(TestFile *f, void *data, size_t len) {
    ShortReadFile *sf = static_cast<ShortReadFile *>(f);
    if (sf->pos >= sf->src_len)
      return 0;
    size_t avail = sf->src_len - sf->pos;
    size_t to_read = len < sf->max_read ? len : sf->max_read;
    if (to_read > avail)
      to_read = avail;
    for (size_t i = 0; i < to_read; ++i)
      reinterpret_cast<char *>(data)[i] = sf->src[sf->pos + i];
    sf->pos += to_read;
    return to_read;
  }

  static ErrorOr<off_t> short_seek(TestFile *f, off_t offset, int whence) {
    ShortReadFile *sf = static_cast<ShortReadFile *>(f);
    if (whence == SEEK_SET)
      sf->pos = static_cast<size_t>(offset);
    return sf->pos;
  }

  static int short_close(TestFile *) { return 0; }
  static void short_destroy(TestFile *f) {
    delete static_cast<ShortReadFile *>(f);
  }

  static constexpr TestFile::Ops SHORT_READ_OPS{
      &short_write, &short_read, &short_seek, &short_close, &short_destroy};

public:
  explicit ShortReadFile(char *buffer, size_t buflen, int bufmode,
                         const char *data, size_t data_len,
                         size_t max_read_bytes)
      : TestCustomFile(&SHORT_READ_OPS, reinterpret_cast<uint8_t *>(buffer),
                       buflen, bufmode, false, FileMode("r")),
        src(data), src_len(data_len), pos(0), max_read(max_read_bytes) {}
};

TEST(LlvmLibcFileTest, ShortReadsUntilLengthOrEOF) {
  constexpr char DATA[] = "0123456789abcdef";
  constexpr size_t DATA_LEN = sizeof(DATA) - 1;
  LIBC_NAMESPACE::AllocChecker ac;

  // Test buffered mode (_IOFBF) with both > bufsize and <= bufsize reads when
  // platform_read returns at most 3 bytes per call (e.g. reading from a pipe).
  char file_buf[8];
  ShortReadFile *f_fbf =
      new (ac) ShortReadFile(file_buf, sizeof(file_buf), _IOFBF, DATA, DATA_LEN,
                             /*max_read_bytes=*/3);
  ASSERT_NE(f_fbf, nullptr);

  char out[32] = {0};
  // Read 5 bytes (<= bufsize): requires two 3-byte platform_read calls,
  // leaving 1 byte buffered and eof == false.
  auto res1 = f_fbf->read(out, 5);
  EXPECT_EQ(res1.value, size_t(5));
  EXPECT_FALSE(f_fbf->iseof());
  EXPECT_FALSE(f_fbf->error());

  // Read remaining 11 bytes + try to read past end (> bufsize): loops until
  // platform_read returns 0 and sets eof == true.
  auto res2 = f_fbf->read(out + 5, 20);
  EXPECT_EQ(res2.value, size_t(11));
  EXPECT_TRUE(f_fbf->iseof());
  EXPECT_FALSE(f_fbf->error());
  EXPECT_STREQ(out, DATA);
  ASSERT_EQ(f_fbf->close(), 0);

  // Test unbuffered mode (_IONBF) with short reads.
  ShortReadFile *f_nbf = new (ac)
      ShortReadFile(nullptr, 0, _IONBF, DATA, DATA_LEN, /*max_read_bytes=*/3);
  ASSERT_NE(f_nbf, nullptr);

  char out_nbf[32] = {0};
  auto res3 = f_nbf->read(out_nbf, 10);
  EXPECT_EQ(res3.value, size_t(10));
  EXPECT_FALSE(f_nbf->iseof());
  auto res4 = f_nbf->read(out_nbf + 10, 10);
  EXPECT_EQ(res4.value, size_t(6));
  EXPECT_TRUE(f_nbf->iseof());
  EXPECT_STREQ(out_nbf, DATA);
  ASSERT_EQ(f_nbf->close(), 0);
}

TEST(LlvmLibcFileTest, RecursiveFileLock) {
  char file_buf[16];
  StringFile *f =
      new_string_file(file_buf, sizeof(file_buf), _IOFBF, false, "w+");
  ASSERT_NE(f, nullptr);

  // Simulate flockfile(f) followed by locked operations (write, ungetc, error,
  // iseof) on the same thread, plus nested lock()/unlock().
  f->lock();
  f->lock();
  ASSERT_EQ(f->write("ab", 2).value, size_t(2));
  ASSERT_EQ(f->flush(), 0);
  auto seek_res = f->seek(0, SEEK_SET);
  ASSERT_TRUE(seek_res.has_value());
  ASSERT_EQ(seek_res.value(), 0);

  char c = 0;
  ASSERT_EQ(f->read_unlocked(&c, 1).value, size_t(1));
  EXPECT_EQ(c, 'a');
  EXPECT_EQ(f->ungetc('x'), int('x'));
  EXPECT_FALSE(f->error());
  EXPECT_FALSE(f->iseof());

  char out[3] = {0};
  ASSERT_EQ(f->read(out, 2).value, size_t(2));
  EXPECT_STREQ(out, "xb");
  f->unlock();
  f->unlock();

  ASSERT_EQ(f->close(), 0);
}

namespace {

struct FailingWriteFile : public TestCustomFile {
  int write_err;
  size_t partial_written;
  int close_ret;
  size_t *close_calls;
  bool *unlinked_before_close;
  size_t *destroy_calls;

  static FileIOResult fail_write(TestFile *f, const void *, size_t) {
    auto *ff = static_cast<FailingWriteFile *>(f);
    return {ff->partial_written, ff->write_err};
  }
  static FileIOResult noop_read(TestFile *, void *, size_t) { return 0; }
  static ErrorOr<off_t> noop_seek(TestFile *, off_t, int) { return 0; }
  static int track_close(TestFile *f) {
    auto *ff = static_cast<FailingWriteFile *>(f);
    if (ff->unlinked_before_close != nullptr)
      *ff->unlinked_before_close = (TestFile::get_first_file() == nullptr);
    if (ff->close_calls != nullptr)
      ++(*ff->close_calls);
    return ff->close_ret;
  }
  static void destroy_file(TestFile *f) {
    auto *ff = static_cast<FailingWriteFile *>(f);
    if (ff->destroy_calls != nullptr)
      ++(*ff->destroy_calls);
    delete ff;
  }

  static constexpr TestFile::Ops OPS{&fail_write, &noop_read, &noop_seek,
                                     &track_close, &destroy_file};

  FailingWriteFile(uint8_t *buf, size_t size, bool owned, int err_code,
                   size_t partial, int close_err, size_t *closes,
                   bool *unlinked = nullptr, bool owned_file = true,
                   size_t *destroys = nullptr, int buf_mode = _IOFBF)
      : TestCustomFile(&OPS, buf, size, buf_mode, owned, FileMode("w"),
                       owned_file),
        write_err(err_code), partial_written(partial), close_ret(close_err),
        close_calls(closes), unlinked_before_close(unlinked),
        destroy_calls(destroys) {}

  FailingWriteFile(uint8_t *buf, size_t size, int buf_mode, int err_code)
      : FailingWriteFile(buf, size, /*owned=*/false, err_code, /*partial=*/0,
                         /*close_err=*/0, /*closes=*/nullptr,
                         /*unlinked=*/nullptr, /*owned_file=*/false,
                         /*destroys=*/nullptr, buf_mode) {}

  using TestFile::BufMode;
  using TestFile::get_bufmode;
  using TestFile::get_bufsize;
};

} // namespace

TEST(LlvmLibcFileTest, CloseUnlinksAndCleansUpOnFlushFailure) {
  auto run_case = [](uint8_t *buf, size_t size, bool owned, int write_err,
                     size_t partial, int close_err, int expected_err) {
    LIBC_NAMESPACE::cpp::scope_exit free_buf([&] {
      if (owned)
        delete[] buf;
    });
    size_t closes = 0;
    bool unlinked = false;
    LIBC_NAMESPACE::AllocChecker ac;
    auto *f = new (ac) FailingWriteFile(buf, size, owned, write_err, partial,
                                        close_err, &closes, &unlinked);
    ASSERT_NE(f, nullptr);
    LIBC_NAMESPACE::cpp::scope_exit cleanup_file([&] {
      TestFile::remove_file(f);
      delete f;
    });
    TestFile::add_file(f);
    ASSERT_EQ(TestFile::get_first_file(), static_cast<TestFile *>(f));

    ASSERT_EQ(f->write("abcd", 4).value, size_t(4));
    free_buf.release();
    cleanup_file.release();
    EXPECT_EQ(f->close(), expected_err);
    EXPECT_EQ(closes, size_t(1));
    EXPECT_TRUE(unlinked);
    EXPECT_EQ(TestFile::get_first_file(), nullptr);
  };

  uint8_t buf[16];
  // Use an error distinct from the EIO fallback to verify buf_result.error is
  // preserved, and verify unlink happens before platform_close runs.
  run_case(buf, sizeof(buf), /*owned=*/false, ENOSPC, 0, 0, ENOSPC);
  // Short write with error == 0 must also fail close() with EIO rather than 0.
  run_case(buf, sizeof(buf), /*owned=*/false, 0, 2, 0, EIO);
  // When both flush and platform_close fail, flush_err takes precedence.
  run_case(buf, sizeof(buf), /*owned=*/false, ENOSPC, 0, EBADF, ENOSPC);
  // When flush succeeds and platform_close fails, close_err is returned.
  run_case(buf, sizeof(buf), /*owned=*/false, 0, 4, EBADF, EBADF);

  // Owned heap buffer must also be freed via delete[] when flush fails.
  LIBC_NAMESPACE::AllocChecker ac;
  uint8_t *heap_buf = new (ac) uint8_t[16];
  ASSERT_TRUE(static_cast<bool>(ac));
  run_case(heap_buf, 16, /*owned=*/true, ENOSPC, 0, 0, ENOSPC);
}

TEST(LlvmLibcFileTest, CloseNonOwnedFileDoesNotDelete) {
  // Stack/non-owned static streams must close cleanly without deleting
  // themselves and remain safe for a subsequent flush().
  size_t writes = 0;
  size_t closes = 0;
  char static_buf[16];
  StaticBufferFile static_f(static_buf, sizeof(static_buf), _IOFBF,
                            /*owned=*/false, FileMode("w"), &writes, nullptr,
                            nullptr, &closes, /*owned_file=*/false);
  ASSERT_EQ(static_f.write("xy", 2).value, size_t(2));
  EXPECT_EQ(static_f.close(), 0);
  EXPECT_EQ(writes, size_t(1));
  EXPECT_EQ(closes, size_t(1));
  // Post-close flush must be a no-op and must not re-write buffered data.
  EXPECT_EQ(static_f.flush(), 0);
  EXPECT_EQ(writes, size_t(1));

  // Non-owned File with an owned heap buffer must free and clear buf on close
  // so subsequent flush() / close() does not use-after-free or double-free.
  LIBC_NAMESPACE::AllocChecker ac;
  char *heap_buf = new (ac) char[16];
  ASSERT_TRUE(static_cast<bool>(ac));
  writes = 0;
  closes = 0;
  StaticBufferFile owned_buf_f(heap_buf, 16, _IOFBF, /*owned=*/true,
                               FileMode("w"), &writes, nullptr, nullptr,
                               &closes, /*owned_file=*/false);
  LIBC_NAMESPACE::cpp::scope_exit close_owned(
      [&] { (void)owned_buf_f.close(); });
  ASSERT_EQ(owned_buf_f.write("ab", 2).value, size_t(2));
  close_owned.release();
  EXPECT_EQ(owned_buf_f.close(), 0);
  EXPECT_EQ(writes, size_t(1));
  EXPECT_EQ(closes, size_t(1));
  EXPECT_EQ(owned_buf_f.flush(), 0);
  EXPECT_EQ(writes, size_t(1));
  EXPECT_EQ(owned_buf_f.close(), 0);
  EXPECT_EQ(closes, size_t(2));

  // Even when flushing buffered writes fails on close(), a non-owned custom
  // File with a non-null destroy hook must reset buffer state, free its owned
  // buffer, invoke ops->close, and NOT invoke ops->destroy on stack storage.
  uint8_t *fail_buf = new (ac) uint8_t[16];
  ASSERT_TRUE(static_cast<bool>(ac));
  closes = 0;
  size_t destroys = 0;
  FailingWriteFile stack_custom(fail_buf, 16, /*owned=*/true, ENOSPC, 0, 0,
                                &closes, /*unlinked=*/nullptr,
                                /*owned_file=*/false, &destroys);
  LIBC_NAMESPACE::cpp::scope_exit close_fail(
      [&] { (void)stack_custom.close(); });
  ASSERT_EQ(stack_custom.write("xy", 2).value, size_t(2));
  close_fail.release();
  EXPECT_EQ(stack_custom.close(), ENOSPC);
  EXPECT_EQ(closes, size_t(1));
  EXPECT_EQ(destroys, size_t(0));
  EXPECT_EQ(stack_custom.flush(), 0);
}

TEST(LlvmLibcFileTest, StaticDispatch) {
  constexpr char PAYLOAD[] = "static dispatch payload";
  char stream_buf[16];
  size_t writes = 0;
  size_t reads = 0;
  size_t seeks = 0;
  size_t closes = 0;

  LIBC_NAMESPACE::AllocChecker ac;
  auto *f = new (ac) StaticBufferFile(stream_buf, sizeof(stream_buf), _IOFBF,
                                      /*owned=*/false, FileMode("w+"), &writes,
                                      &reads, &seeks, &closes);
  ASSERT_NE(f, nullptr);
  scope_exit close_f([&] { EXPECT_EQ(f->close(), 0); });
  EXPECT_EQ(f->get_dispatch_kind(), TestFile::DispatchKind::STATIC);

  ASSERT_EQ(f->write("hi", 2).value, size_t(2));
  EXPECT_EQ(writes, size_t(0)); // Buffered before flush.
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(writes, size_t(1));

  auto seek_res = f->seek(0, SEEK_SET);
  ASSERT_TRUE(seek_res.has_value());
  ASSERT_EQ(seek_res.value(), 0);
  ASSERT_EQ(f->write(PAYLOAD, sizeof(PAYLOAD)).value, sizeof(PAYLOAD));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_STREQ(f->get_str(), PAYLOAD);

  seek_res = f->seek(0, SEEK_SET);
  ASSERT_TRUE(seek_res.has_value());
  ASSERT_EQ(seek_res.value(), 0);
  auto tell_res = f->tell();
  ASSERT_TRUE(tell_res.has_value());
  EXPECT_EQ(tell_res.value(), off_t(0));

  char out[sizeof(PAYLOAD)] = {0};
  ASSERT_EQ(f->read(out, sizeof(PAYLOAD)).value, sizeof(PAYLOAD));
  EXPECT_STREQ(out, PAYLOAD);
  EXPECT_GT(reads, size_t(0));
  EXPECT_GT(seeks, size_t(0));

  char extra = 0;
  EXPECT_EQ(f->read(&extra, 1).value, size_t(0));
  EXPECT_TRUE(f->iseof());
  ASSERT_EQ(f->ungetc('!'), static_cast<int>('!'));
  EXPECT_FALSE(f->iseof());
  ASSERT_EQ(f->read(&extra, 1).value, size_t(1));
  EXPECT_EQ(extra, '!');

  close_f.release();
  ASSERT_EQ(f->close(), 0);
  EXPECT_EQ(closes, size_t(1));
}

TEST(LlvmLibcFileTest, StaticAndCustomCoexist) {
  char static_buf[32];
  size_t static_writes = 0;
  size_t static_reads = 0;
  size_t static_seeks = 0;
  size_t static_closes = 0;

  LIBC_NAMESPACE::AllocChecker ac;
  auto *static_f = new (ac) StaticBufferFile(
      static_buf, sizeof(static_buf), _IOFBF, /*owned=*/false, FileMode("w+"),
      &static_writes, &static_reads, &static_seeks, &static_closes);
  ASSERT_NE(static_f, nullptr);
  scope_exit close_static([&] { EXPECT_EQ(static_f->close(), 0); });
  EXPECT_EQ(static_f->get_dispatch_kind(), TestFile::DispatchKind::STATIC);

  constexpr char STATIC_MSG[] = "static fast path";
  ASSERT_EQ(static_f->write(STATIC_MSG, sizeof(STATIC_MSG)).value,
            sizeof(STATIC_MSG));
  ASSERT_EQ(static_f->flush(), 0);
  EXPECT_EQ(static_writes, size_t(1));
  auto seek_res = static_f->seek(0, SEEK_SET);
  ASSERT_TRUE(seek_res.has_value());
  ASSERT_EQ(seek_res.value(), 0);
  EXPECT_EQ(static_seeks, size_t(1));

  char read_back[sizeof(STATIC_MSG)] = {0};
  ASSERT_EQ(static_f->read(read_back, sizeof(STATIC_MSG)).value,
            sizeof(STATIC_MSG));
  EXPECT_STREQ(read_back, STATIC_MSG);
  EXPECT_EQ(static_reads, size_t(1));

  // Simultaneously exercise a CUSTOM stream via TestFile * and confirm it does
  // not invoke TestFilePlatform.
  char custom_buf[32];
  StringFile *custom_f =
      new_string_file(custom_buf, sizeof(custom_buf), _IOFBF, false, "w+");
  ASSERT_NE(custom_f, nullptr);
  scope_exit close_custom([&] { EXPECT_EQ(custom_f->close(), 0); });
  EXPECT_EQ(custom_f->get_dispatch_kind(), TestFile::DispatchKind::CUSTOM);

  constexpr char CUSTOM_MSG[] = "custom ops path";
  ASSERT_EQ(custom_f->write(CUSTOM_MSG, sizeof(CUSTOM_MSG)).value,
            sizeof(CUSTOM_MSG));
  ASSERT_EQ(custom_f->flush(), 0);
  EXPECT_STREQ(custom_f->get_str(), CUSTOM_MSG);

  EXPECT_EQ(static_writes, size_t(1));
  EXPECT_EQ(static_reads, size_t(1));
  EXPECT_EQ(static_seeks, size_t(1));

  close_custom.release();
  ASSERT_EQ(custom_f->close(), 0);
  EXPECT_EQ(static_closes, size_t(0));

  close_static.release();
  ASSERT_EQ(static_f->close(), 0);
  EXPECT_EQ(static_closes, size_t(1));
}

TEST(LlvmLibcFileTest, CustomNullHookFallback) {
  static constexpr TestFile::Ops NULL_OPS{nullptr, nullptr, nullptr, nullptr};
  uint8_t write_buf[16];
  TestCustomFile f(&NULL_OPS, write_buf, sizeof(write_buf), _IOFBF,
                   /*owned=*/false, FileMode("r+"));
  EXPECT_EQ(f.get_dispatch_kind(), TestFile::DispatchKind::CUSTOM);

  // default_write fails with EBADF and sets the error flag once flushed.
  constexpr char DATA[] = "unwritable output exceeding buffer";
  auto write_res = f.write(DATA, sizeof(DATA));
  EXPECT_TRUE(write_res.has_error());
  EXPECT_EQ(write_res.error, EBADF);
  EXPECT_EQ(write_res.value, size_t(0));
  EXPECT_TRUE(f.error());
  EXPECT_EQ(f.flush(), 0);

  // default_seek reports ESPIPE for non-seekable streams.
  auto seek_res = f.seek(0, SEEK_SET);
  ASSERT_FALSE(seek_res.has_value());
  EXPECT_EQ(seek_res.error(), ESPIPE);

  auto tell_res = f.tell();
  ASSERT_FALSE(tell_res.has_value());
  EXPECT_EQ(tell_res.error(), ESPIPE);

  // default_read fails with EBADF and sets the error flag (not EOF).
  uint8_t read_buf[16];
  TestCustomFile rf(&NULL_OPS, read_buf, sizeof(read_buf), _IOFBF,
                    /*owned=*/false, FileMode("r+"));
  char out[8] = {0};
  auto read_res = rf.read(out, sizeof(out));
  EXPECT_TRUE(read_res.has_error());
  EXPECT_EQ(read_res.error, EBADF);
  EXPECT_EQ(read_res.value, size_t(0));
  EXPECT_TRUE(rf.error());
  EXPECT_FALSE(rf.iseof());

  // ungetc clears err and still works on top of a stream with null read hook.
  ASSERT_EQ(rf.ungetc('Q'), static_cast<int>('Q'));
  EXPECT_FALSE(rf.error());
  EXPECT_FALSE(rf.iseof());
  ASSERT_EQ(rf.read(out, 1).value, size_t(1));
  EXPECT_EQ(out[0], 'Q');

  // default_close is a no-op returning 0.
  EXPECT_EQ(f.close(), 0);
  EXPECT_EQ(rf.close(), 0);
}

namespace {

struct DetachPlatform;
using DetachBaseFile = LIBC_NAMESPACE::FileImpl<DetachPlatform>;

class DetachStreamBase : public DetachBaseFile {
  size_t *platform_writes = nullptr;
  size_t *platform_reads = nullptr;
  size_t *platform_closes = nullptr;

  friend struct DetachPlatform;

public:
  DetachStreamBase(CustomTag tag, uint8_t *buf, size_t size, int bufmode,
                   bool owned, FileMode mode, size_t *pw, size_t *pr,
                   size_t *pc)
      : DetachBaseFile(tag, buf, size, bufmode, owned, mode),
        platform_writes(pw), platform_reads(pr), platform_closes(pc) {}

  DetachStreamBase(uint8_t *buf, size_t size, int bufmode, bool owned,
                   FileMode mode, size_t *pw, size_t *pr, size_t *pc)
      : DetachBaseFile(buf, size, bufmode, owned, mode), platform_writes(pw),
        platform_reads(pr), platform_closes(pc) {}
};

struct DetachPlatform {
  using StreamBase = DetachStreamBase;
  static constexpr bool SUPPORTS_CUSTOM_STREAMS = true;

  static FileIOResult write(DetachBaseFile *f, const void *, size_t len) {
    auto *sb = static_cast<DetachStreamBase *>(f);
    ++(*sb->platform_writes);
    return len;
  }
  static FileIOResult read(DetachBaseFile *f, void *, size_t) {
    auto *sb = static_cast<DetachStreamBase *>(f);
    ++(*sb->platform_reads);
    return 0;
  }
  static ErrorOr<off_t> seek(DetachBaseFile *, off_t, int) { return 0; }
  static int close_handle(DetachBaseFile *f) {
    auto *sb = static_cast<DetachStreamBase *>(f);
    ++(*sb->platform_closes);
    return 0;
  }
  static void destroy(DetachBaseFile *f) {
    delete static_cast<DetachStreamBase *>(f);
  }
};

class DetachableCustomFile
    : public LIBC_NAMESPACE::CustomFileImpl<DetachPlatform> {
  size_t *custom_writes;
  size_t *custom_closes;
  size_t *custom_destroys;

  static FileIOResult c_write(DetachBaseFile *f, const void *, size_t len) {
    ++(*static_cast<DetachableCustomFile *>(f)->custom_writes);
    return len;
  }
  static int c_close(DetachBaseFile *f) {
    ++(*static_cast<DetachableCustomFile *>(f)->custom_closes);
    return 0;
  }
  static void c_destroy(DetachBaseFile *f) {
    auto *df = static_cast<DetachableCustomFile *>(f);
    ++(*df->custom_destroys);
    delete df;
  }

  static constexpr DetachBaseFile::Ops OPS{&c_write, nullptr, nullptr, &c_close,
                                           &c_destroy};

public:
  DetachableCustomFile(uint8_t *buf, size_t size, size_t *pw, size_t *pr,
                       size_t *pc, size_t *cw, size_t *cc, size_t *cd)
      : CustomFileImpl(&OPS, buf, size, _IOFBF, /*owned=*/false, FileMode("w+"),
                       pw, pr, pc),
        custom_writes(cw), custom_closes(cc), custom_destroys(cd) {}
};

} // namespace

// Minimal platform opting out of custom streams via SUPPORTS_CUSTOM_STREAMS.
// Intentionally omits StreamBase, marks StaticOnlyStream final, and explicitly
// instantiates FileImpl<StaticOnlyPlatform> to verify CustomFileImpl is never
// instantiated when SUPPORTS_CUSTOM_STREAMS == false.
struct StaticOnlyPlatform;
using StaticOnlyFile = LIBC_NAMESPACE::FileImpl<StaticOnlyPlatform>;

class StaticOnlyStream final : public StaticOnlyFile {
  char data[32] = {0};
  size_t pos = 0;
  size_t len = 0;
  size_t *closes = nullptr;

  friend struct StaticOnlyPlatform;

public:
  StaticOnlyStream(uint8_t *buf, size_t size, FileMode mode, size_t *c)
      : StaticOnlyFile(buf, size, _IOFBF, /*owned=*/false, mode,
                       /*owned_file=*/false),
        closes(c) {}
  const char *str() const { return data; }
};

struct StaticOnlyPlatform {
  static constexpr bool SUPPORTS_CUSTOM_STREAMS = false;

  static FileIOResult write(StaticOnlyFile *f, const void *src, size_t n) {
    auto *s = static_cast<StaticOnlyStream *>(f);
    size_t i = 0;
    for (; i < n && s->pos < sizeof(s->data); ++i, ++s->pos)
      s->data[s->pos] = reinterpret_cast<const char *>(src)[i];
    if (s->pos > s->len)
      s->len = s->pos;
    return i;
  }
  static FileIOResult read(StaticOnlyFile *f, void *dst, size_t n) {
    auto *s = static_cast<StaticOnlyStream *>(f);
    size_t i = 0;
    for (; i < n && s->pos < s->len; ++i, ++s->pos)
      reinterpret_cast<char *>(dst)[i] = s->data[s->pos];
    return i;
  }
  static ErrorOr<off_t> seek(StaticOnlyFile *f, off_t offset, int whence) {
    auto *s = static_cast<StaticOnlyStream *>(f);
    if (whence == SEEK_SET)
      s->pos = static_cast<size_t>(offset);
    return static_cast<off_t>(s->pos);
  }
  static int close_handle(StaticOnlyFile *f) {
    ++(*static_cast<StaticOnlyStream *>(f)->closes);
    return 0;
  }
  static void destroy(StaticOnlyFile *f) {
    delete static_cast<StaticOnlyStream *>(f);
  }
};

namespace LIBC_NAMESPACE_DECL {
template class FileImpl<StaticOnlyPlatform>;
} // namespace LIBC_NAMESPACE_DECL

TEST(LlvmLibcFileTest, DetachForReopenSwitchesToStaticPathAndPreservesDestroy) {
  uint8_t buf[16];
  size_t pw = 0, pr = 0, pc = 0;
  size_t cw = 0, cc = 0, cd = 0;
  LIBC_NAMESPACE::AllocChecker ac;
  auto *f = new (ac)
      DetachableCustomFile(buf, sizeof(buf), &pw, &pr, &pc, &cw, &cc, &cd);
  ASSERT_NE(f, nullptr);
  scope_exit close_f([&] { (void)f->close(); });
  EXPECT_EQ(f->get_dispatch_kind(), DetachBaseFile::DispatchKind::CUSTOM);

  ASSERT_EQ(f->write("abc", 3).value, size_t(3));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(cw, size_t(1));
  EXPECT_EQ(pw, size_t(0));

  // Detach transitions to DETACHED: custom close runs once, subsequent I/O hits
  // DetachPlatform directly, and close() runs DetachPlatform::close_handle +
  // derived c_destroy (never c_close a second time).
  f->detach_for_reopen();
  EXPECT_EQ(f->get_dispatch_kind(), DetachBaseFile::DispatchKind::DETACHED);
  EXPECT_EQ(cc, size_t(1));

  ASSERT_EQ(f->write("xyz", 3).value, size_t(3));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(cw, size_t(1));
  EXPECT_EQ(pw, size_t(1));

  char ch = 0;
  EXPECT_EQ(f->read(&ch, 1).value, size_t(0));
  EXPECT_EQ(pr, size_t(1));

  close_f.release();
  EXPECT_EQ(f->close(), 0);
  EXPECT_EQ(cc, size_t(1));
  EXPECT_EQ(pc, size_t(1));
  EXPECT_EQ(cd, size_t(1));
}

TEST(LlvmLibcFileTest, StaticOnlyPlatformWithoutCustomStreams) {
  uint8_t buf[16];
  size_t closes = 0;
  StaticOnlyStream s(buf, sizeof(buf), FileMode("w+"), &closes);
  EXPECT_EQ(s.get_dispatch_kind(), StaticOnlyFile::DispatchKind::STATIC);

  constexpr char MSG[] = "baremetal static";
  ASSERT_EQ(s.write(MSG, sizeof(MSG)).value, sizeof(MSG));
  ASSERT_EQ(s.flush(), 0);
  EXPECT_STREQ(s.str(), MSG);

  auto seek_res = s.seek(0, SEEK_SET);
  ASSERT_TRUE(seek_res.has_value());
  ASSERT_EQ(seek_res.value(), 0);

  char out[sizeof(MSG)] = {0};
  ASSERT_EQ(s.read(out, sizeof(MSG)).value, sizeof(MSG));
  EXPECT_STREQ(out, MSG);
  EXPECT_EQ(s.close(), 0);
  EXPECT_EQ(closes, size_t(1));
}

namespace {

class BufferTestFile : public TestCustomFile {
  static FileIOResult record_write(TestFile *f, const void *, size_t len) {
    auto *bf = static_cast<BufferTestFile *>(f);
    if (bf->write_count < 4)
      bf->write_lens[bf->write_count] = len;
    ++bf->write_count;
    return len;
  }
  static FileIOResult fill_read(TestFile *, void *data, size_t len) {
    auto *dst = static_cast<char *>(data);
    for (size_t i = 0; i < len; ++i)
      dst[i] = 'a';
    return len;
  }
  static ErrorOr<off_t> fake_seek(TestFile *f, off_t, int) {
    auto *bf = static_cast<BufferTestFile *>(f);
    ++bf->seek_calls;
    return bf->seek_return;
  }
  static int noop_close(TestFile *) { return 0; }

  static constexpr TestFile::Ops OPS{&record_write, &fill_read, &fake_seek,
                                     &noop_close};

public:
  size_t write_lens[4] = {};
  size_t write_count = 0;
  off_t seek_return = 0;
  size_t seek_calls = 0;

  using TestFile::get_bufsize;

  BufferTestFile(uint8_t *buf, size_t size, int buf_mode, FileMode mode)
      : TestCustomFile(&OPS, buf, size, buf_mode, /*owned=*/false, mode,
                       /*owned_file=*/false) {}
};

} // namespace

TEST(LlvmLibcFileTest, SetBufferAllocExceedsMaxSize) {
  static_assert(TestFile::MAX_BUFFER_SIZE ==
                static_cast<uint32_t>(
                    LIBC_NAMESPACE::cpp::numeric_limits<int32_t>::max()));

  constexpr size_t OVER_MAX =
      static_cast<size_t>(TestFile::MAX_BUFFER_SIZE) + 1;

  char init_buf[16] = {};
  StringFile *f =
      new_string_file(init_buf, sizeof(init_buf), _IOFBF, false, "w");
  ASSERT_NE(f, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_f([&] { EXPECT_EQ(f->close(), 0); });

  // Oversized allocation requests fail with ENOMEM without disturbing an
  // existing non-owned buffer or buffering mode.
  EXPECT_EQ(f->set_buffer(nullptr, OVER_MAX, _IOFBF), ENOMEM);
  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    constexpr size_t TWO_POW_32 =
        static_cast<size_t>(
            LIBC_NAMESPACE::cpp::numeric_limits<uint32_t>::max()) +
        1;
    EXPECT_EQ(f->set_buffer(nullptr, TWO_POW_32, _IOLBF), ENOMEM);
  }

  ASSERT_EQ(f->write("hello\n", 6).value, size_t(6));
  EXPECT_EQ(f->get_pos(), size_t(0));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(f->get_pos(), size_t(6));

  // Same for an owned buffer.
  ASSERT_EQ(f->set_buffer(nullptr, 16, _IOFBF), 0);
  EXPECT_EQ(f->set_buffer(nullptr, OVER_MAX, _IOFBF), ENOMEM);
  ASSERT_EQ(f->write("world\n", 6).value, size_t(6));
  EXPECT_EQ(f->get_pos(), size_t(6));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(f->get_pos(), size_t(12));

  // _IONBF does not allocate, so an oversized size argument is ignored.
  ASSERT_EQ(f->set_buffer(nullptr, OVER_MAX, _IONBF), 0);
  ASSERT_EQ(f->write("!", 1).value, size_t(1));
  EXPECT_EQ(f->get_pos(), size_t(13));
  EXPECT_MEM_EQ(MemoryView("hello\nworld\n!", 13),
                MemoryView(f->get_str(), 13));
}

TEST(LlvmLibcFileTest, SetBufferCallerBufferClampsLargeSize) {
  constexpr size_t OVER_MAX =
      static_cast<size_t>(TestFile::MAX_BUFFER_SIZE) + 1;
  uint8_t buf[16] = {};

  BufferTestFile f(nullptr, 0, _IONBF, FileMode("w"));
  LIBC_NAMESPACE::cpp::scope_exit close_f([&] { EXPECT_EQ(f.close(), 0); });

  ASSERT_EQ(f.set_buffer(buf, sizeof(buf), _IOFBF), 0);
  EXPECT_EQ(f.get_bufsize(), uint32_t(sizeof(buf)));

  ASSERT_EQ(f.set_buffer(buf, OVER_MAX, _IOFBF), 0);
  EXPECT_EQ(f.get_bufsize(), TestFile::MAX_BUFFER_SIZE);

  BufferTestFile f_ctor(buf, OVER_MAX, _IOFBF, FileMode("r"));
  LIBC_NAMESPACE::cpp::scope_exit close_ctor(
      [&] { EXPECT_EQ(f_ctor.close(), 0); });
  EXPECT_EQ(f_ctor.get_bufsize(), TestFile::MAX_BUFFER_SIZE);

  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    constexpr size_t TWO_POW_32 =
        static_cast<size_t>(
            LIBC_NAMESPACE::cpp::numeric_limits<uint32_t>::max()) +
        1;
    // 2^32 would truncate to 0 under a naive uint32_t cast.
    ASSERT_EQ(f.set_buffer(buf, TWO_POW_32, _IOFBF), 0);
    EXPECT_EQ(f.get_bufsize(), TestFile::MAX_BUFFER_SIZE);

    BufferTestFile f_ctor32(buf, TWO_POW_32, _IOFBF, FileMode("r"));
    LIBC_NAMESPACE::cpp::scope_exit close_ctor32(
        [&] { EXPECT_EQ(f_ctor32.close(), 0); });
    EXPECT_EQ(f_ctor32.get_bufsize(), TestFile::MAX_BUFFER_SIZE);
  }
}

TEST(LlvmLibcFileTest, WriteBufferedBoundaryLengths) {
  uint8_t buf[8] = {};
  BufferTestFile f(buf, sizeof(buf), _IOFBF, FileMode("w"));
  LIBC_NAMESPACE::cpp::scope_exit close_f([&] { EXPECT_EQ(f.close(), 0); });

  // len == bufspace (5): fills buffer without flushing yet.
  ASSERT_EQ(f.write("abc", 3).value, size_t(3));
  ASSERT_EQ(f.write("defgh", 5).value, size_t(5));
  EXPECT_EQ(f.write_count, size_t(0));
  ASSERT_EQ(f.flush(), 0);
  ASSERT_EQ(f.write_count, size_t(1));
  EXPECT_EQ(f.write_lens[0], size_t(8));

  // bufspace < len < bufspace + bufsize (7): flushes 8, buffers 2.
  f.write_count = 0;
  ASSERT_EQ(f.write("123", 3).value, size_t(3));
  ASSERT_EQ(f.write("4567890", 7).value, size_t(7));
  ASSERT_EQ(f.write_count, size_t(1));
  EXPECT_EQ(f.write_lens[0], size_t(8));
  ASSERT_EQ(f.flush(), 0);
  ASSERT_EQ(f.write_count, size_t(2));
  EXPECT_EQ(f.write_lens[1], size_t(2));

  // len == bufspace + bufsize (13): flushes 8, writes remainder 8 directly.
  f.write_count = 0;
  ASSERT_EQ(f.write("ABC", 3).value, size_t(3));
  ASSERT_EQ(f.write("DEFGHIJKLMNOP", 13).value, size_t(13));
  ASSERT_EQ(f.write_count, size_t(2));
  EXPECT_EQ(f.write_lens[0], size_t(8));
  EXPECT_EQ(f.write_lens[1], size_t(8));

  // len == bufspace + bufsize + 1 (14): bypasses buffering (flushes 3, then
  // 14).
  f.write_count = 0;
  ASSERT_EQ(f.write("abc", 3).value, size_t(3));
  ASSERT_EQ(f.write("defghijklmnopq", 14).value, size_t(14));
  ASSERT_EQ(f.write_count, size_t(2));
  EXPECT_EQ(f.write_lens[0], size_t(3));
  EXPECT_EQ(f.write_lens[1], size_t(14));
}

TEST(LlvmLibcFileTest, SeekAndTellOffsetOverflow) {
  uint8_t rbuf[16] = {};
  BufferTestFile rf(rbuf, sizeof(rbuf), _IOFBF, FileMode("r"));
  LIBC_NAMESPACE::cpp::scope_exit close_rf([&] { EXPECT_EQ(rf.close(), 0); });
  char ch = 0;
  ASSERT_EQ(rf.read(&ch, 1).value, size_t(1));
  auto seek_res =
      rf.seek(LIBC_NAMESPACE::cpp::numeric_limits<off_t>::min(), SEEK_CUR);
  ASSERT_FALSE(seek_res.has_value());
  EXPECT_EQ(seek_res.error(), EOVERFLOW);
  EXPECT_EQ(rf.seek_calls, size_t(0));

  uint8_t wbuf[16] = {};
  BufferTestFile wf(wbuf, sizeof(wbuf), _IOFBF, FileMode("w"));
  LIBC_NAMESPACE::cpp::scope_exit close_wf([&] { EXPECT_EQ(wf.close(), 0); });
  wf.seek_return = LIBC_NAMESPACE::cpp::numeric_limits<off_t>::max();
  ASSERT_EQ(wf.write("abc", 3).value, size_t(3));
  auto tell_res = wf.tell();
  ASSERT_FALSE(tell_res.has_value());
  EXPECT_EQ(tell_res.error(), EOVERFLOW);
  EXPECT_EQ(wf.seek_calls, size_t(1));
}

namespace {

class NoopFile : public TestCustomFile {
  static FileIOResult noop_write(TestFile *, const void *, size_t len) {
    return len;
  }
  static FileIOResult noop_read(TestFile *, void *, size_t) { return 0; }
  static ErrorOr<off_t> noop_seek(TestFile *, off_t, int) { return 0; }
  static int noop_close(TestFile *) { return 0; }

  static constexpr TestFile::Ops OPS{&noop_write, &noop_read, &noop_seek,
                                     &noop_close};

public:
  using TestFile::BufMode;
  using TestFile::get_bufmode;
  using TestFile::parse_bufmode;

  constexpr NoopFile(uint8_t *buf, size_t size, int buf_mode, FileMode mode)
      : TestCustomFile(&OPS, buf, size, buf_mode, /*owned=*/false, mode,
                       /*owned_file=*/false) {}
};

} // namespace

TEST(LlvmLibcFileTest, BufModeParseAndConstexprInit) {
  using BufMode = NoopFile::BufMode;

  static_assert(NoopFile::parse_bufmode(_IOFBF).value() == BufMode::FULL);
  static_assert(NoopFile::parse_bufmode(_IOLBF).value() == BufMode::LINE);
  static_assert(NoopFile::parse_bufmode(_IONBF).value() == BufMode::NONE);

  static_assert(!NoopFile::parse_bufmode(-1).has_value());
  static_assert(!NoopFile::parse_bufmode(0x100).has_value());
  static_assert(!NoopFile::parse_bufmode(0x101).has_value());
  static_assert(!NoopFile::parse_bufmode(0x102).has_value());
  static_assert(
      !NoopFile::parse_bufmode(LIBC_NAMESPACE::cpp::numeric_limits<int>::min())
           .has_value());
  static_assert(
      !NoopFile::parse_bufmode(LIBC_NAMESPACE::cpp::numeric_limits<int>::max())
           .has_value());

  static uint8_t static_buf[16] = {};
  constexpr NoopFile CONSTEXPR_FBF(static_buf, sizeof(static_buf), _IOFBF,
                                   FileMode::WRITE_MODE);
  constexpr NoopFile CONSTEXPR_LBF(static_buf, sizeof(static_buf), _IOLBF,
                                   FileMode::WRITE_MODE);
  constexpr NoopFile CONSTEXPR_NBF(nullptr, 0, _IONBF, FileMode::WRITE_MODE);
  static_assert(CONSTEXPR_FBF.get_bufmode() == BufMode::FULL);
  static_assert(CONSTEXPR_LBF.get_bufmode() == BufMode::LINE);
  static_assert(CONSTEXPR_NBF.get_bufmode() == BufMode::NONE);
}

TEST(LlvmLibcFileTest, BufModeSetBufferAndCloseTransitions) {
  using BufMode = StringFile::BufMode;

  char buf[16] = {};
  StringFile *f = new_string_file(buf, sizeof(buf), _IOFBF, false, "w+");
  ASSERT_NE(f, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_f([&] { EXPECT_EQ(f->close(), 0); });

  EXPECT_EQ(f->get_bufmode(), BufMode::FULL);

  // Full buffering holds a newline until flushed.
  ASSERT_EQ(f->write("a\n", 2).value, size_t(2));
  EXPECT_EQ(f->get_pos(), size_t(0));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(f->get_pos(), size_t(2));

  // Invalid modes (including 8-bit/2-bit aliases) fail with EINVAL without
  // changing the stored mode.
  EXPECT_EQ(f->set_buffer(buf, sizeof(buf), -1), EINVAL);
  EXPECT_EQ(f->set_buffer(buf, sizeof(buf), 0x100), EINVAL);
  EXPECT_EQ(f->get_bufmode(), BufMode::FULL);

  // Line buffering flushes on newline; unbuffered writes immediately.
  ASSERT_EQ(f->set_buffer(buf, sizeof(buf), _IOLBF), 0);
  EXPECT_EQ(f->get_bufmode(), BufMode::LINE);
  ASSERT_EQ(f->write("b", 1).value, size_t(1));
  EXPECT_EQ(f->get_pos(), size_t(2));
  ASSERT_EQ(f->write("c\n", 2).value, size_t(2));
  EXPECT_EQ(f->get_pos(), size_t(5));

  ASSERT_EQ(f->set_buffer(nullptr, 0, _IONBF), 0);
  EXPECT_EQ(f->get_bufmode(), BufMode::NONE);
  ASSERT_EQ(f->write("d", 1).value, size_t(1));
  EXPECT_EQ(f->get_pos(), size_t(6));

  // Zero-sized null buffer coerces _IOFBF and _IOLBF to BufMode::NONE.
  ASSERT_EQ(f->set_buffer(nullptr, 0, _IOFBF), 0);
  EXPECT_EQ(f->get_bufmode(), BufMode::NONE);
  ASSERT_EQ(f->write("e", 1).value, size_t(1));
  EXPECT_EQ(f->get_pos(), size_t(7));

  ASSERT_EQ(f->set_buffer(nullptr, 0, _IOLBF), 0);
  EXPECT_EQ(f->get_bufmode(), BufMode::NONE);
  ASSERT_EQ(f->write("f", 1).value, size_t(1));
  EXPECT_EQ(f->get_pos(), size_t(8));

  EXPECT_MEM_EQ(MemoryView("a\nbc\ndef", 8), MemoryView(f->get_str(), 8));

  // Verify read buffering dispatch across unbuffered, line, and full modes.
  f->reset_and_fill("0123456789abcdef", 16);
  char ch = 0;
  ASSERT_EQ(f->read(&ch, 1).value, size_t(1));
  EXPECT_EQ(ch, '0');
  EXPECT_EQ(f->get_pos(), size_t(1));

  const int buffered_modes[] = {_IOLBF, _IOFBF};
  for (int mode : buffered_modes) {
    ASSERT_EQ(f->set_buffer(buf, sizeof(buf), mode), 0);
    ASSERT_EQ(f->seek(0, SEEK_SET).value(), 0);
    ASSERT_EQ(f->read(&ch, 1).value, size_t(1));
    EXPECT_EQ(ch, '0');
    EXPECT_EQ(f->get_pos(), sizeof(buf));
  }

  // Owned buffer closed on a non-owned File resets bufmode to BufMode::NONE.
  NoopFile noop(nullptr, 0, _IONBF, FileMode::WRITE_MODE);
  LIBC_NAMESPACE::cpp::scope_exit close_noop([&] { (void)noop.close(); });
  ASSERT_EQ(noop.set_buffer(nullptr, 16, _IOFBF), 0);
  EXPECT_EQ(noop.get_bufmode(), BufMode::FULL);
  close_noop.release();
  ASSERT_EQ(noop.close(), 0);
  EXPECT_EQ(noop.get_bufmode(), BufMode::NONE);
}

#if !defined(NDEBUG) && LIBC_TEST_SUBPROCESS_TESTS
#if defined(LIBC_FULL_BUILD) && !defined(LIBC_COPT_USE_C_ASSERT)
#define EXPECT_ASSERT_FAILS(stmt) EXPECT_EXITS(stmt, 255)
#else
#define EXPECT_ASSERT_FAILS(stmt) EXPECT_DEATH(stmt, WITH_SIGNAL(-1))
#endif

TEST(LlvmLibcFileTest, InvalidConstructorBufModeAsserts) {
  EXPECT_ASSERT_FAILS([] {
    uint8_t buf[16] = {};
    NoopFile f(buf, sizeof(buf), 0x100, FileMode::WRITE_MODE);
    (void)f;
  });
}

#undef EXPECT_ASSERT_FAILS
#elif defined(NDEBUG)
TEST(LlvmLibcFileTest, InvalidConstructorBufModeFallsBackToUnbuffered) {
  static uint8_t static_buf[16] = {};
  constexpr NoopFile F(static_buf, sizeof(static_buf), 0x100,
                       FileMode::WRITE_MODE);
  static_assert(F.get_bufmode() == NoopFile::BufMode::NONE);

  char buf[16] = {};
  StringFile *f = new_string_file(buf, sizeof(buf), 0x100, false, "w+");
  ASSERT_NE(f, nullptr);
  LIBC_NAMESPACE::cpp::scope_exit close_f([&] { EXPECT_EQ(f->close(), 0); });
  EXPECT_EQ(f->get_bufmode(), StringFile::BufMode::NONE);
  ASSERT_EQ(f->write("xy", 2).value, size_t(2));
  EXPECT_EQ(f->get_pos(), size_t(2));
}
#endif

TEST(LlvmLibcFileTest, UnbufferedWritePropagatesError) {
  FailingWriteFile f(/*buf=*/nullptr, /*size=*/0, /*buf_mode=*/_IONBF,
                     /*err_code=*/EPIPE);
  scope_exit close_f([&] { EXPECT_EQ(f.close(), 0); });
  FileIOResult res = f.write("hello", 5);
  EXPECT_EQ(res.error, EPIPE);
  EXPECT_EQ(res.value, size_t(0));
  EXPECT_TRUE(f.error());
}

TEST(LlvmLibcFileTest, LineBufferedWritePropagatesError) {
  uint8_t buf[8] = {};
  FailingWriteFile f(buf, sizeof(buf), /*buf_mode=*/_IOLBF,
                     /*err_code=*/EPIPE);
  scope_exit close_f([&] { EXPECT_EQ(f.close(), 0); });
  FileIOResult res = f.write("abc\ndef", 7);
  EXPECT_EQ(res.error, EPIPE);
  EXPECT_EQ(res.value, size_t(0));
  EXPECT_TRUE(f.error());
}

namespace {

struct ExhaustibleCapacityWriteFile : public TestCustomFile {
  size_t remaining;
  int write_err;

  static FileIOResult limited_write(TestFile *f, const void *, size_t len) {
    auto *wf = static_cast<ExhaustibleCapacityWriteFile *>(f);
    if (len <= wf->remaining) {
      wf->remaining -= len;
      return len;
    }
    const size_t n = wf->remaining;
    wf->remaining = 0;
    return {n, wf->write_err};
  }

  static constexpr TestFile::Ops OPS{&limited_write, nullptr, nullptr, nullptr};

  ExhaustibleCapacityWriteFile(uint8_t *buf, size_t size, int buf_mode,
                               size_t capacity, int err_code)
      : TestCustomFile(&OPS, buf, size, buf_mode, /*owned=*/false,
                       FileMode::WRITE_MODE, /*owned_file=*/false),
        remaining(capacity), write_err(err_code) {}
};

struct ErrorWriteFile : public TestCustomFile {
  size_t partial_written;
  int write_err;
  size_t read_calls = 0;

  static FileIOResult fail_write(TestFile *f, const void *, size_t) {
    auto *ef = static_cast<ErrorWriteFile *>(f);
    return {ef->partial_written, ef->write_err};
  }
  static FileIOResult count_read(TestFile *f, void *, size_t) {
    ++static_cast<ErrorWriteFile *>(f)->read_calls;
    return 0;
  }

  static constexpr TestFile::Ops OPS{&fail_write, &count_read, nullptr,
                                     nullptr};

  ErrorWriteFile(uint8_t *buf, size_t size, int bufmode, FileMode mode,
                 size_t partial, int err_code)
      : TestCustomFile(&OPS, buf, size, bufmode, /*owned=*/false, mode,
                       /*owned_file=*/false),
        partial_written(partial), write_err(err_code) {}
};

} // namespace

TEST(LlvmLibcFileTest, LineBufferedWriteOfRemainderPropagatesError) {
  uint8_t buf[4] = {};
  ExhaustibleCapacityWriteFile f(buf, sizeof(buf), _IOLBF, /*capacity=*/4,
                                 /*err_code=*/EPIPE);
  scope_exit close_f([&] { EXPECT_EQ(f.close(), 0); });
  // When the write fails during `12345`, the error should be propagated.
  FileIOResult res = f.write("ab\n12345", 8);
  EXPECT_EQ(res.error, EPIPE);
  EXPECT_EQ(res.value, size_t(4));
  EXPECT_TRUE(f.error());
}

TEST(LlvmLibcFileTest, UnbufferedAndLineBufferedWritePropagateError) {
  auto check_write = [](uint8_t *buf, size_t bufsize, int bufmode,
                        const char *data, size_t len, size_t partial,
                        int err_code) {
    ErrorWriteFile f(buf, bufsize, bufmode, FileMode("w"), partial, err_code);
    scope_exit close_f([&] { EXPECT_EQ(f.close(), 0); });
    auto res = f.write(data, len);
    EXPECT_EQ(res.value, partial);
    EXPECT_TRUE(res.has_error());
    EXPECT_EQ(res.error, err_code);
    EXPECT_TRUE(f.error());
  };

  check_write(nullptr, 0, _IONBF, "abc", 3, /*partial=*/0, EIO);
  // Partial failing unbuffered write preserves both byte count and error.
  check_write(nullptr, 0, _IONBF, "abc", 3, /*partial=*/1, ENOSPC);
  // Line-buffered newline flush preserves both partial count and error.
  uint8_t buf[16] = {};
  check_write(buf, sizeof(buf), _IOLBF, "ab\ncd", 5, /*partial=*/2, ENOSPC);
}

TEST(LlvmLibcFileTest, ReadAfterWriteResetsBufferState) {
  char file_buf[16];
  StringFile *f =
      new_string_file(file_buf, sizeof(file_buf), _IOFBF, false, "w+");
  ASSERT_NE(f, nullptr);
  scope_exit close_file([&] { EXPECT_EQ(f->close(), 0); });
  f->reset_and_fill("hello", 5);

  // Buffer a write so prev_op == WRITE and pos > 0 while read_limit == 0.
  ASSERT_EQ(f->write("abc", 3).value, size_t(3));

  // Transitioning directly to read must flush pending output and reset buffer
  // indices instead of underflowing (read_limit - pos) or discarding writes.
  char out[3] = {0};
  auto res = f->read(out, 2);
  EXPECT_FALSE(res.has_error());
  EXPECT_EQ(res.value, size_t(2));
  EXPECT_STREQ(out, "lo");
  EXPECT_STREQ(f->get_str(), "abclo");
}

TEST(LlvmLibcFileTest, ReadAfterWritePropagatesFlushError) {
  // Explicit write error during WRITE -> READ flush aborts read without
  // invoking the underlying read op.
  {
    uint8_t buf[16] = {};
    ErrorWriteFile f(buf, sizeof(buf), _IOFBF, FileMode("w+"), /*partial=*/0,
                     ENOSPC);
    scope_exit close_f([&] { EXPECT_EQ(f.close(), ENOSPC); });
    ASSERT_EQ(f.write("abc", 3).value, size_t(3));

    char out[4] = {};
    auto res = f.read(out, sizeof(out));
    EXPECT_EQ(res.value, size_t(0));
    EXPECT_TRUE(res.has_error());
    EXPECT_EQ(res.error, ENOSPC);
    EXPECT_TRUE(f.error());
    EXPECT_EQ(f.read_calls, size_t(0));
  }

  // Short write with error == 0 must fail both flush() and WRITE -> READ with
  // EIO rather than silently succeeding.
  {
    uint8_t buf[16] = {};
    ErrorWriteFile f(buf, sizeof(buf), _IOFBF, FileMode("w+"), /*partial=*/1,
                     0);
    scope_exit close_f([&] { EXPECT_EQ(f.close(), EIO); });
    ASSERT_EQ(f.write("abc", 3).value, size_t(3));

    EXPECT_EQ(f.flush(), EIO);
    EXPECT_TRUE(f.error());

    char out[4] = {};
    auto res = f.read(out, sizeof(out));
    EXPECT_EQ(res.value, size_t(0));
    EXPECT_TRUE(res.has_error());
    EXPECT_EQ(res.error, EIO);
    EXPECT_TRUE(f.error());
    EXPECT_EQ(f.read_calls, size_t(0));
  }
}

TEST(LlvmLibcFileTest, SetBufferResizeAndReleaseOwnedBuffer) {
  constexpr char DATA[] = "still\nworks";
  char ext_buf[16];
  StringFile *f = new_string_file(nullptr, 0, _IONBF, /*owned=*/false, "w+");
  ASSERT_NE(f, nullptr);
  scope_exit close_f([&] { EXPECT_EQ(f->close(), 0); });

  // Establish an owned uint8_t[] buffer, then resize and switch to unbuffered
  // and caller-owned buffers to verify new[] / delete[] lifecycle handling.
  ASSERT_EQ(f->set_buffer(nullptr, 16, _IOFBF), 0);
  EXPECT_EQ(f->get_bufmode(), StringFile::BufMode::FULL);

  ASSERT_EQ(f->set_buffer(nullptr, 32, _IOFBF), 0);
  EXPECT_EQ(f->get_bufmode(), StringFile::BufMode::FULL);
  ASSERT_EQ(f->write(DATA, sizeof(DATA) - 1).value, sizeof(DATA) - 1);
  EXPECT_EQ(f->get_pos(), size_t(0));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_STREQ(f->get_str(), DATA);

  ASSERT_EQ(f->set_buffer(nullptr, 0, _IONBF), 0);
  EXPECT_EQ(f->get_bufmode(), StringFile::BufMode::NONE);
  ASSERT_EQ(f->write("!", 1).value, size_t(1));
  EXPECT_EQ(f->get_pos(), sizeof(DATA));

  ASSERT_EQ(f->set_buffer(nullptr, 24, _IOFBF), 0);
  EXPECT_EQ(f->get_bufmode(), StringFile::BufMode::FULL);
  ASSERT_EQ(f->set_buffer(ext_buf, sizeof(ext_buf), _IOFBF), 0);
  EXPECT_EQ(f->get_bufmode(), StringFile::BufMode::FULL);
  ASSERT_EQ(f->write("ok", 2).value, size_t(2));
  EXPECT_EQ(f->get_pos(), sizeof(DATA));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_EQ(f->get_pos(), sizeof(DATA) + 2);
  EXPECT_MEM_EQ(MemoryView("still\nworks!ok", sizeof(DATA) + 2),
                MemoryView(f->get_str(), sizeof(DATA) + 2));
}

namespace {

struct ToggleFailWriteFile : public TestCustomFile {
  int fail_err = 0;
  char out[16] = {};
  size_t out_len = 0;

  static FileIOResult write_fn(TestFile *f, const void *data, size_t len) {
    auto *tf = static_cast<ToggleFailWriteFile *>(f);
    if (tf->fail_err != 0)
      return {0, tf->fail_err};
    for (size_t i = 0; i < len && tf->out_len < sizeof(tf->out) - 1; ++i)
      tf->out[tf->out_len++] = static_cast<const char *>(data)[i];
    return len;
  }

  static constexpr TestFile::Ops OPS{&write_fn, nullptr, nullptr, nullptr};

  using TestFile::BufMode;
  using TestFile::get_bufmode;
  using TestFile::get_bufsize;

  ToggleFailWriteFile()
      : TestCustomFile(&OPS, nullptr, 0, _IONBF, /*owned=*/false, FileMode("w"),
                       /*owned_file=*/false) {}
};

struct NonSeekableReadFile : public TestCustomFile {
  const char *src;
  size_t src_len;
  size_t pos = 0;

  static FileIOResult read_fn(TestFile *f, void *data, size_t len) {
    auto *nf = static_cast<NonSeekableReadFile *>(f);
    if (nf->pos >= nf->src_len)
      return 0;
    size_t avail = nf->src_len - nf->pos;
    size_t to_copy = len < avail ? len : avail;
    for (size_t i = 0; i < to_copy; ++i)
      static_cast<char *>(data)[i] = nf->src[nf->pos + i];
    nf->pos += to_copy;
    return to_copy;
  }

  // Passing nullptr for seek installs internal::default_seek (ESPIPE).
  static constexpr TestFile::Ops OPS{nullptr, &read_fn, nullptr, nullptr};

  using TestFile::BufMode;
  using TestFile::get_bufmode;
  using TestFile::get_bufsize;

  NonSeekableReadFile(const char *data, size_t len)
      : TestCustomFile(&OPS, nullptr, 0, _IONBF, /*owned=*/false, FileMode("r"),
                       /*owned_file=*/false),
        src(data), src_len(len) {}
};

} // namespace

TEST(LlvmLibcFileTest, SetBufferFlushesPendingData) {
  // Buffered writes must be flushed before replacing or freeing the buffer.
  {
    StringFile *f = new_string_file(nullptr, 0, _IONBF, /*owned=*/false, "w+");
    ASSERT_NE(f, nullptr);
    scope_exit close_f([&] { EXPECT_EQ(f->close(), 0); });

    ASSERT_EQ(f->set_buffer(nullptr, 16, _IOFBF), 0);
    ASSERT_EQ(f->write("hello", 5).value, size_t(5));
    EXPECT_EQ(f->get_pos(), size_t(0));

    ASSERT_EQ(f->set_buffer(nullptr, 32, _IOFBF), 0);
    EXPECT_EQ(f->get_pos(), size_t(5));
    EXPECT_STREQ(f->get_str(), "hello");

    ASSERT_EQ(f->write(" world", 6).value, size_t(6));
    EXPECT_EQ(f->get_pos(), size_t(5));

    ASSERT_EQ(f->set_buffer(nullptr, 0, _IONBF), 0);
    EXPECT_EQ(f->get_pos(), size_t(11));
    EXPECT_STREQ(f->get_str(), "hello world");

    ASSERT_EQ(f->write("!", 1).value, size_t(1));
    EXPECT_STREQ(f->get_str(), "hello world!");
  }

  // Buffered reads must rewind unread bytes and reset buffer indices.
  {
    StaticBufferFile f(nullptr, 0, _IONBF, /*owned=*/false, FileMode("r"),
                       nullptr, nullptr, nullptr, nullptr,
                       /*owned_file=*/false);
    scope_exit close_f([&] { EXPECT_EQ(f.close(), 0); });
    f.reset_and_fill("abcdef", 6);
    ASSERT_EQ(f.set_buffer(nullptr, 16, _IOFBF), 0);

    char out[5] = {};
    ASSERT_EQ(f.read(out, 2).value, size_t(2));
    EXPECT_STREQ(out, "ab");
    // All 6 bytes were prefetched into the 16-byte buffer.
    EXPECT_EQ(f.get_pos(), size_t(6));

    // set_buffer() must rewind the 4 unread bytes before replacing the buffer.
    ASSERT_EQ(f.set_buffer(nullptr, 8, _IOFBF), 0);
    EXPECT_EQ(f.get_pos(), size_t(2));
    ASSERT_EQ(f.read(out, 4).value, size_t(4));
    EXPECT_STREQ(out, "cdef");
  }

  // Non-seekable read streams with unread buffered bytes fail set_buffer() with
  // ESPIPE and preserve the existing buffer and unread data; once drained,
  // set_buffer() succeeds without seeking.
  {
    NonSeekableReadFile nf("abcdefghij", 10);
    scope_exit close_nf([&] { EXPECT_EQ(nf.close(), 0); });
    ASSERT_EQ(nf.set_buffer(nullptr, 6, _IOFBF), 0);

    char out[5] = {};
    ASSERT_EQ(nf.read(out, 2).value, size_t(2));
    EXPECT_STREQ(out, "ab");
    EXPECT_EQ(nf.pos, size_t(6));

    EXPECT_EQ(nf.set_buffer(nullptr, 4, _IOLBF), ESPIPE);
    EXPECT_FALSE(nf.error());
    EXPECT_EQ(nf.get_bufmode(), NonSeekableReadFile::BufMode::FULL);
    EXPECT_EQ(nf.get_bufsize(), uint32_t(6));
    EXPECT_EQ(nf.pos, size_t(6));

    // Buffered "cdef" remains intact; draining it lets set_buffer() succeed.
    ASSERT_EQ(nf.read(out, 4).value, size_t(4));
    EXPECT_STREQ(out, "cdef");
    ASSERT_EQ(nf.set_buffer(nullptr, 4, _IOFBF), 0);
    EXPECT_EQ(nf.get_bufsize(), uint32_t(4));
    ASSERT_EQ(nf.read(out, 4).value, size_t(4));
    EXPECT_STREQ(out, "ghij");
  }

  // set_buffer() fails with EINVAL and preserves ungetc() pushback at offset 0
  // (where rewinding is impossible), clears pushback when rewinding succeeds,
  // and switching to _IONBF still allows subsequent ungetc() via ungetc_buf.
  {
    StaticBufferFile f(nullptr, 0, _IONBF, /*owned=*/false, FileMode("r"),
                       nullptr, nullptr, nullptr, nullptr,
                       /*owned_file=*/false);
    scope_exit close_f([&] { EXPECT_EQ(f.close(), 0); });
    f.reset_and_fill("abcdef", 6);
    ASSERT_EQ(f.set_buffer(nullptr, 8, _IOFBF), 0);

    ASSERT_EQ(f.ungetc('X'), int('X'));
    EXPECT_EQ(f.set_buffer(nullptr, 16, _IOFBF), EINVAL);
    EXPECT_FALSE(f.error());
    EXPECT_EQ(f.get_pos(), size_t(0));

    char c = 0;
    ASSERT_EQ(f.read(&c, 1).value, size_t(1));
    EXPECT_EQ(c, 'X');
    ASSERT_EQ(f.set_buffer(nullptr, 16, _IOFBF), 0);

    char out[3] = {};
    ASSERT_EQ(f.read(out, 2).value, size_t(2));
    EXPECT_STREQ(out, "ab");

    ASSERT_EQ(f.ungetc('Y'), int('Y'));
    ASSERT_EQ(f.set_buffer(nullptr, 0, _IONBF), 0);

    ASSERT_EQ(f.ungetc('Z'), int('Z'));
    ASSERT_EQ(f.read(&c, 1).value, size_t(1));
    EXPECT_EQ(c, 'Z');
    ASSERT_EQ(f.read(&c, 1).value, size_t(1));
    EXPECT_EQ(c, 'b');
  }

  // Calling set_buffer() while the recursive file lock is held succeeds and
  // flushes pending buffered writes.
  {
    StringFile *f = new_string_file(nullptr, 0, _IONBF, /*owned=*/false, "w+");
    ASSERT_NE(f, nullptr);
    scope_exit close_f([&] { EXPECT_EQ(f->close(), 0); });
    ASSERT_EQ(f->set_buffer(nullptr, 16, _IOFBF), 0);

    f->lock();
    scope_exit unlock_f([&] { f->unlock(); });
    ASSERT_EQ(f->write("locked", 6).value, size_t(6));
    EXPECT_EQ(f->get_pos(), size_t(0));
    ASSERT_EQ(f->set_buffer(nullptr, 32, _IOFBF), 0);
    EXPECT_EQ(f->get_pos(), size_t(6));
    EXPECT_STREQ(f->get_str(), "locked");
  }

  // Owned-buffer flush failure preserves the owned buffer, mode, size, and
  // buffered payload across allocating and non-allocating set_buffer calls.
  {
    ToggleFailWriteFile tf;
    scope_exit close_tf([&] { EXPECT_EQ(tf.close(), 0); });
    ASSERT_EQ(tf.set_buffer(nullptr, 16, _IOFBF), 0);
    ASSERT_EQ(tf.write("abc", 3).value, size_t(3));

    tf.fail_err = ENOSPC;
    EXPECT_EQ(tf.set_buffer(nullptr, 32, _IOLBF), ENOSPC);
    EXPECT_TRUE(tf.error());
    EXPECT_EQ(tf.get_bufmode(), ToggleFailWriteFile::BufMode::FULL);
    EXPECT_EQ(tf.get_bufsize(), uint32_t(16));

    EXPECT_EQ(tf.set_buffer(nullptr, 0, _IONBF), ENOSPC);
    EXPECT_EQ(tf.get_bufmode(), ToggleFailWriteFile::BufMode::FULL);
    EXPECT_EQ(tf.get_bufsize(), uint32_t(16));

    // Clearing the failure allows the preserved buffer payload to flush intact.
    tf.fail_err = 0;
    tf.clearerr();
    ASSERT_EQ(tf.flush(), 0);
    EXPECT_STREQ(tf.out, "abc");
  }

  // Caller-owned buffer flush failure preserves buffer, mode, and size.
  {
    uint8_t fail_buf[16] = {};
    FailingWriteFile ff(fail_buf, sizeof(fail_buf), _IOFBF, ENOSPC);
    scope_exit close_ff([&] { EXPECT_EQ(ff.close(), ENOSPC); });
    ASSERT_EQ(ff.write("abc", 3).value, size_t(3));
    EXPECT_EQ(ff.set_buffer(nullptr, 32, _IOLBF), ENOSPC);
    EXPECT_TRUE(ff.error());
    EXPECT_EQ(ff.get_bufmode(), FailingWriteFile::BufMode::FULL);
    EXPECT_EQ(ff.get_bufsize(), uint32_t(sizeof(fail_buf)));
  }

  // Short write with error == 0 fails set_buffer with EIO and preserves state.
  {
    uint8_t fail_buf[16] = {};
    FailingWriteFile ff(fail_buf, sizeof(fail_buf), /*owned=*/false,
                        /*err_code=*/0, /*partial=*/1, /*close_err=*/0,
                        /*closes=*/nullptr, /*unlinked=*/nullptr,
                        /*owned_file=*/false);
    scope_exit close_ff([&] { EXPECT_EQ(ff.close(), EIO); });
    ASSERT_EQ(ff.write("abc", 3).value, size_t(3));
    EXPECT_EQ(ff.set_buffer(nullptr, 32, _IOLBF), EIO);
    EXPECT_TRUE(ff.error());
    EXPECT_EQ(ff.get_bufmode(), FailingWriteFile::BufMode::FULL);
    EXPECT_EQ(ff.get_bufsize(), uint32_t(sizeof(fail_buf)));
  }
}

// Under full build, hermetic tests use HermeticTestUtils's fixed 1 MiB bump
// allocator, so requesting TestFile::MAX_BUFFER_SIZE passes the buffer-size
// cap and deterministically fails operator new[] with ENOMEM.
#ifdef LIBC_FULL_BUILD
static void verify_alloc_failure_preserves_buffer(StringFile *f) {
  // Buffered writes before the failing set_buffer must remain buffered (ENOMEM
  // returns before flushing or mutating the stream).
  ASSERT_EQ(f->write("still\n", 6).value, size_t(6));
  EXPECT_EQ(f->get_pos(), size_t(0));

  EXPECT_EQ(f->set_buffer(nullptr, TestFile::MAX_BUFFER_SIZE, _IOLBF), ENOMEM);
  EXPECT_EQ(f->get_bufmode(), StringFile::BufMode::FULL);
  EXPECT_EQ(f->get_pos(), size_t(0));

  // Subsequent writes containing '\n' must also stay buffered (_IOFBF intact).
  ASSERT_EQ(f->write("works\n", 6).value, size_t(6));
  EXPECT_EQ(f->get_pos(), size_t(0));
  ASSERT_EQ(f->flush(), 0);
  EXPECT_STREQ(f->get_str(), "still\nworks\n");
}

TEST(LlvmLibcFileTest, SetBufferAllocationFailurePreservesBuffer) {
  // Owned buffer path.
  StringFile *f_owned =
      new_string_file(nullptr, 0, _IONBF, /*owned=*/false, "w+");
  ASSERT_NE(f_owned, nullptr);
  scope_exit close_owned([&] { EXPECT_EQ(f_owned->close(), 0); });
  ASSERT_EQ(f_owned->set_buffer(nullptr, 16, _IOFBF), 0);
  verify_alloc_failure_preserves_buffer(f_owned);

  // Non-owned buffer path.
  char ext_buf[16];
  StringFile *f_ext = new_string_file(ext_buf, sizeof(ext_buf), _IOFBF,
                                      /*owned=*/false, "w+");
  ASSERT_NE(f_ext, nullptr);
  scope_exit close_ext([&] { EXPECT_EQ(f_ext->close(), 0); });
  verify_alloc_failure_preserves_buffer(f_ext);
}
#endif
