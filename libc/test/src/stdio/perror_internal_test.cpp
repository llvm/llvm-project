//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for perror_internal.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/algorithm.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/CPP/stringstream.h"
#include "src/__support/File/file_io_result.h"
#include "src/stdio/perror_internal.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::FileIOResult;
using LIBC_NAMESPACE::cpp::min;
using LIBC_NAMESPACE::cpp::optional;
using LIBC_NAMESPACE::cpp::string_view;
using LIBC_NAMESPACE::cpp::StringStream;
using LIBC_NAMESPACE::internal::write_perror_message;

namespace {

struct RecordingWriter {
  static constexpr size_t CAPACITY = 256;

  struct Fault {
    size_t call_index;
    FileIOResult result;
  };

  char buf[CAPACITY];
  StringStream stream{buf};
  size_t call_count = 0;
  optional<Fault> fault;

  RecordingWriter() = default;
  RecordingWriter(size_t fault_index, FileIOResult fault_result)
      : fault(Fault{fault_index, fault_result}) {}

  FileIOResult operator()(const char *data, size_t size) {
    FileIOResult result = (fault && call_count == fault->call_index)
                              ? fault->result
                              : FileIOResult(size);
    ++call_count;
    size_t bytes_to_copy = min(result.value, size);
    stream << string_view(data, bytes_to_copy);
    return {bytes_to_copy, result.error};
  }

  string_view output() const { return stream.str(); }
};

} // namespace

TEST(LlvmLibcPerrorInternalTest, NonEmptyPrefixFormatsWithColonAndNewline) {
  RecordingWriter writer;
  EXPECT_EQ(write_perror_message("getentropy() failed", EDOM, writer), 0);
  EXPECT_EQ(writer.call_count, size_t{4});
  EXPECT_EQ(
      writer.output(),
      string_view("getentropy() failed: Numerical argument out of domain\n"));
}

TEST(LlvmLibcPerrorInternalTest, NullOrEmptyPrefixOmitsSeparator) {
  struct PrefixCase {
    const char *prefix;
    int err_num;
    string_view expected_output;
  };

  constexpr PrefixCase CASES[] = {
      {nullptr, 0, "Success\n"},
      {"", ERANGE, "Numerical result out of range\n"},
      {"\0ignored", EILSEQ,
       "Invalid or incomplete multibyte or wide character\n"},
  };

  for (const PrefixCase &tc : CASES) {
    RecordingWriter writer;
    EXPECT_EQ(write_perror_message(tc.prefix, tc.err_num, writer), 0);
    EXPECT_EQ(writer.call_count, size_t{2});
    EXPECT_EQ(writer.output(), tc.expected_output);
  }
}

TEST(LlvmLibcPerrorInternalTest, UnknownErrorExcludesEmbeddedNull) {
  RecordingWriter prefixed;
  EXPECT_EQ(write_perror_message("op", 9999, prefixed), 0);
  EXPECT_EQ(prefixed.output(), string_view("op: Unknown error 9999\n"));

  RecordingWriter unprefixed;
  EXPECT_EQ(write_perror_message(nullptr, -1, unprefixed), 0);
  EXPECT_EQ(unprefixed.output(), string_view("Unknown error -1\n"));
}

TEST(LlvmLibcPerrorInternalTest, WriteErrorStopsAtEachChunkAndReturnsErrno) {
  struct FailureCase {
    size_t fail_index;
    int injected_errno;
    string_view expected_output;
  };

  constexpr FailureCase CASES[] = {
      {0, EIO, ""},
      {1, ENOSPC, "ctx"},
      {2, EPIPE, "ctx: "},
      {3, EIO, "ctx: Success"},
  };

  for (const FailureCase &tc : CASES) {
    RecordingWriter writer(tc.fail_index, {0, tc.injected_errno});
    EXPECT_EQ(write_perror_message("ctx", 0, writer), tc.injected_errno);
    EXPECT_EQ(writer.call_count, tc.fail_index + 1);
    EXPECT_EQ(writer.output(), tc.expected_output);
  }
}

TEST(LlvmLibcPerrorInternalTest, WriteErrorReturnedEvenOnFullByteCount) {
  constexpr string_view PREFIX = "ctx";
  RecordingWriter writer(0, {PREFIX.size(), EIO});
  EXPECT_EQ(write_perror_message(PREFIX.data(), 0, writer), EIO);
  EXPECT_EQ(writer.call_count, size_t{1});
  EXPECT_EQ(writer.output(), PREFIX);
}

TEST(LlvmLibcPerrorInternalTest, ShortWriteWithoutErrnoStopsEarly) {
  struct ShortWriteCase {
    size_t fail_index;
    size_t bytes_written;
    string_view expected_output;
  };

  constexpr ShortWriteCase CASES[] = {
      {0, 2, "pr"},
      {2, 0, "prefix: "},
  };

  for (const ShortWriteCase &tc : CASES) {
    RecordingWriter writer(tc.fail_index, {tc.bytes_written, 0});
    EXPECT_EQ(write_perror_message("prefix", 0, writer), 0);
    EXPECT_EQ(writer.call_count, tc.fail_index + 1);
    EXPECT_EQ(writer.output(), tc.expected_output);
  }
}
