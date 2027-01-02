//===-- Unittests for perror ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/stdio/perror.h"

#include "src/__support/libc_errno.h"

#ifdef LIBC_COPT_STDIO_GENERIC_PERROR_TEST
#include "hdr/errno_macros.h"
#include "hdr/stdio_macros.h"
#include "hdr/types/FILE.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/algorithm.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/CPP/stringstream.h"
#include "src/__support/File/file.h"
#include "src/__support/File/file_io_result.h"
#include "src/__support/File/file_mode.h"
#include "src/__support/File/platform_file.h"
#include "src/stdio/stderr.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#endif

#include "test/UnitTest/Test.h"

// The standard says perror prints directly to stderr and returns nothing. This
// makes it rather difficult to test automatically.

// TODO: figure out redirecting stderr so this test can check correctness.
TEST(LlvmLibcPerrorTest, PrintOut) {
  LIBC_NAMESPACE::libc_errno = 0;
  constexpr char simple[] = "A simple string";
  LIBC_NAMESPACE::perror(simple);

  // stick to stdc errno values, specifically 0, EDOM, ERANGE, and EILSEQ.
  LIBC_NAMESPACE::libc_errno = EDOM;
  LIBC_NAMESPACE::perror("Print this and an error");

  LIBC_NAMESPACE::libc_errno = EILSEQ;
  LIBC_NAMESPACE::perror("\0 shouldn't print this.");

  LIBC_NAMESPACE::libc_errno = ERANGE;
  LIBC_NAMESPACE::perror(nullptr);
}

#ifdef LIBC_COPT_STDIO_GENERIC_PERROR_TEST

using LIBC_NAMESPACE::CustomFile;
using LIBC_NAMESPACE::File;
using LIBC_NAMESPACE::FileIOResult;
using LIBC_NAMESPACE::FileMode;
using LIBC_NAMESPACE::cpp::min;
using LIBC_NAMESPACE::cpp::optional;
using LIBC_NAMESPACE::cpp::string_view;
using LIBC_NAMESPACE::cpp::StringStream;

namespace {

class FakeStderrFile final : public CustomFile {
  static constexpr size_t CAPACITY = 256;

  struct Fault {
    size_t call_index;
    FileIOResult result;
  };

  char buf[CAPACITY];
  StringStream stream{buf};
  size_t write_calls = 0;
  optional<Fault> fault;

  FileIOResult record_write(const void *data, size_t size) {
    FileIOResult result = (fault && write_calls == fault->call_index)
                              ? fault->result
                              : FileIOResult(size);
    ++write_calls;
    size_t to_copy = min(result.value, size);
    stream << string_view(static_cast<const char *>(data), to_copy);
    return {to_copy, result.error};
  }

  static FileIOResult fake_write(File *file, const void *data, size_t size) {
    return static_cast<FakeStderrFile *>(file)->record_write(data, size);
  }

  static constexpr File::Ops FAKE_STDERR_OPS{&fake_write, /*r=*/nullptr,
                                             /*s=*/nullptr, /*c=*/nullptr};

public:
  // Use _IOFBF with a null, zero-sized buffer so File::write_unlocked()
  // forwards each write directly through write_unlocked_nbf() and preserves
  // FileIOResult errors (unlike _IONBF, which drops the error field).
  FakeStderrFile()
      : CustomFile(&FAKE_STDERR_OPS, nullptr, 0, _IOFBF, /*owned=*/false,
                   FileMode::WRITE_MODE) {}

  void inject_fault(size_t call_index, FileIOResult fault_result) {
    fault = optional<Fault>(Fault{call_index, fault_result});
  }

  void reset() {
    stream = StringStream(buf);
    write_calls = 0;
    fault.reset();
    clearerr_unlocked();
  }

  size_t writes() const { return write_calls; }
  string_view output() const { return stream.str(); }
};

class LlvmLibcPerrorGenericTest
    : public LIBC_NAMESPACE::testing::ErrnoCheckingTest {
protected:
  FakeStderrFile fake_stderr;
  ::FILE *saved_stderr = nullptr;

  void SetUp() override {
    ErrnoCheckingTest::SetUp();
    saved_stderr = LIBC_NAMESPACE::stderr;
    LIBC_NAMESPACE::stderr = reinterpret_cast<::FILE *>(&fake_stderr);
  }

  void TearDown() override {
    LIBC_NAMESPACE::stderr = saved_stderr;
    ErrnoCheckingTest::TearDown();
  }
};

} // namespace

TEST_F(LlvmLibcPerrorGenericTest, FormatsWithPrefixAndPreservesErrno) {
  libc_errno = EDOM;
  LIBC_NAMESPACE::perror("getentropy() failed");
  ASSERT_ERRNO_EQ(EDOM);
  EXPECT_EQ(
      fake_stderr.output(),
      string_view("getentropy() failed: Numerical argument out of domain\n"));
}

TEST_F(LlvmLibcPerrorGenericTest,
       NullOrEmptyPrefixOmitsSeparatorAndPreservesErrno) {
  struct PrefixCase {
    const char *prefix;
    int err_num;
    string_view expected_output;
  };

  constexpr PrefixCase CASES[] = {
      {nullptr, ERANGE, "Numerical result out of range\n"},
      {"", EILSEQ, "Invalid or incomplete multibyte or wide character\n"},
      {"\0ignored", EDOM, "Numerical argument out of domain\n"},
  };

  for (const PrefixCase &tc : CASES) {
    fake_stderr.reset();
    libc_errno = tc.err_num;
    LIBC_NAMESPACE::perror(tc.prefix);
    ASSERT_ERRNO_EQ(tc.err_num);
    EXPECT_EQ(fake_stderr.output(), tc.expected_output);
  }
}

TEST_F(LlvmLibcPerrorGenericTest, WriteErrorUpdatesErrnoAndStopsEarly) {
  constexpr size_t SEPARATOR_CHUNK_INDEX = 1;
  fake_stderr.inject_fault(SEPARATOR_CHUNK_INDEX, {0, EIO});

  libc_errno = EDOM;
  LIBC_NAMESPACE::perror("ctx");
  ASSERT_ERRNO_EQ(EIO);
  EXPECT_EQ(fake_stderr.writes(), SEPARATOR_CHUNK_INDEX + 1);
  EXPECT_EQ(fake_stderr.output(), string_view("ctx"));
}

TEST_F(LlvmLibcPerrorGenericTest, UnknownErrorExcludesEmbeddedNull) {
  libc_errno = 9999;
  LIBC_NAMESPACE::perror("op");
  ASSERT_ERRNO_EQ(9999);
  EXPECT_EQ(fake_stderr.output(), string_view("op: Unknown error 9999\n"));

  fake_stderr.reset();
  libc_errno = -1;
  LIBC_NAMESPACE::perror(nullptr);
  ASSERT_ERRNO_EQ(-1);
  EXPECT_EQ(fake_stderr.output(), string_view("Unknown error -1\n"));
}

TEST_F(LlvmLibcPerrorGenericTest, WriteErrorReturnedEvenOnFullByteCount) {
  constexpr string_view PREFIX = "ctx";
  fake_stderr.inject_fault(0, {PREFIX.size(), EIO});

  libc_errno = 0;
  LIBC_NAMESPACE::perror(PREFIX.data());
  ASSERT_ERRNO_EQ(EIO);
  EXPECT_EQ(fake_stderr.writes(), size_t{1});
  EXPECT_EQ(fake_stderr.output(), PREFIX);
}

TEST_F(LlvmLibcPerrorGenericTest,
       ShortWriteWithoutErrorStopsEarlyAndPreservesErrno) {
  constexpr size_t PARTIAL_WRITE_LEN = 2;
  fake_stderr.inject_fault(0, {PARTIAL_WRITE_LEN, 0});

  libc_errno = EDOM;
  LIBC_NAMESPACE::perror("prefix");
  ASSERT_ERRNO_EQ(EDOM);
  EXPECT_EQ(fake_stderr.writes(), size_t{1});
  EXPECT_EQ(fake_stderr.output(), string_view("pr"));
}

#endif // LIBC_COPT_STDIO_GENERIC_PERROR_TEST
