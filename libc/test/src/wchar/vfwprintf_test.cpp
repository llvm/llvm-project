//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Contains unit tests for the vfwprintf function.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/types/size_t.h"
#include "hdr/types/wchar_t.h"
#include "hdr/wchar_macros.h"
#include "src/__support/CPP/scope.h"
#ifndef LIBC_COPT_STDIO_USE_SYSTEM_FILE
#include "src/stdio/fclose.h"
#include "src/stdio/ferror.h"
#include "src/stdio/fopen.h"
#include "src/stdio/fread.h"
#include "src/stdio/remove.h"
#include "src/wchar/fwide.h"
#else
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#endif // LIBC_COPT_STDIO_USE_SYSTEM_FILE
#include "src/wchar/vfwprintf.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/MemoryMatcher.h"
#include "test/UnitTest/Test.h"

#include <stdarg.h>

namespace printf_test {
#ifndef LIBC_COPT_STDIO_USE_SYSTEM_FILE
using LIBC_NAMESPACE::fclose;
using LIBC_NAMESPACE::ferror;
using LIBC_NAMESPACE::fopen;
using LIBC_NAMESPACE::fread;
using LIBC_NAMESPACE::fwide;
using LIBC_NAMESPACE::remove;
#else  // defined(LIBC_COPT_STDIO_USE_SYSTEM_FILE)
using ::fclose;
using ::ferror;
using ::fopen;
using ::fread;
using ::fwide;
using ::remove;

class ScopedUTF8Locale {
  char *previous = nullptr;
  bool active = false;

public:
  ScopedUTF8Locale() {
    const char *current = ::setlocale(LC_CTYPE, nullptr);
    if (!current)
      return;

    size_t size = ::strlen(current) + 1;
    previous = static_cast<char *>(::malloc(size));
    if (!previous)
      return;

    ::memcpy(previous, current, size);
    active = ::setlocale(LC_CTYPE, "C.UTF-8") != nullptr;
    if (!active)
      active = ::setlocale(LC_CTYPE, "en_US.UTF-8") != nullptr;
  }

  ~ScopedUTF8Locale() {
    if (previous) {
      ::setlocale(LC_CTYPE, previous);
      ::free(previous);
    }
  }

  bool valid() const { return active; }
};
#endif // LIBC_COPT_STDIO_USE_SYSTEM_FILE

} // namespace printf_test

using LIBC_NAMESPACE::cpp::scope_exit;
using LIBC_NAMESPACE::testing::MemoryView;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;

using LlvmLibcVFWPrintfTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

static int close_and_reset(::FILE *&file) {
  int result = printf_test::fclose(file);
  file = nullptr;
  return result;
}

static int call_vfwprintf(::FILE *__restrict stream,
                          const wchar_t *__restrict format, ...) {
  va_list vlist;
  va_start(vlist, format);
  int ret = LIBC_NAMESPACE::vfwprintf(stream, format, vlist);
  va_end(vlist);
  return ret;
}

TEST_F(LlvmLibcVFWPrintfTest, EmptyFormat) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_empty.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(printf_test::fwide(file, 0), 0);
  EXPECT_EQ(call_vfwprintf(file, L""), 0);
  EXPECT_GT(printf_test::fwide(file, 0), 0);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[1];
  EXPECT_EQ(printf_test::fread(buffer, 1, 1, file), size_t(0));

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, SimpleNoConv) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_simple.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"Hello LLVM"), 10);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[32] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file),
            size_t(10));
  EXPECT_STREQ(buffer, "Hello LLVM");

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, PercentConv) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_percent.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"abc %% def"), 9);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[32] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file), size_t(9));
  EXPECT_STREQ(buffer, "abc % def");

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, IntegerConv) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_integer.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"%d %u %x %o", -42, 42u, 255u, 8u), 12);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[32] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file),
            size_t(12));
  EXPECT_STREQ(buffer, "-42 42 ff 10");

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, CharAndStringConv) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_strings.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"%c %lc %s %ls", 'A',
                           static_cast<wint_t>(L'B'), "Hello", L"LLVM"),
            14);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[32] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file),
            size_t(14));
  EXPECT_STREQ(buffer, "A B Hello LLVM");

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, FieldWidthAndPrecision) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_width.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"%5d %.3ls", 42, L"LLVM"), 9);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[32] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file), size_t(9));
  EXPECT_STREQ(buffer, "   42 LLV");

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, UnicodeOutput) {
#ifdef LIBC_COPT_STDIO_USE_SYSTEM_FILE
  printf_test::ScopedUTF8Locale utf8_locale;
  ASSERT_TRUE(utf8_locale.valid());
#endif

  const auto FILENAME = libc_make_test_file_path("vfwprintf_utf8.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  // Three wide characters represented by six UTF-8 bytes.
  EXPECT_EQ(call_vfwprintf(file, L"a\u00A2\u20AC"), 3);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[16] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file), size_t(6));
  EXPECT_STREQ(buffer, "a\xC2\xA2\xE2\x82\xAC");

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, LargeOutput) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_large.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  // Exercise the writer overflow callback.
  EXPECT_EQ(call_vfwprintf(file, L"%1024d", 7), 1024);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[1025] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer), file), size_t(1024));

  char expected[1024];
  for (size_t i = 0; i < 1023; ++i)
    expected[i] = ' ';
  expected[1023] = '7';

  EXPECT_MEM_EQ(MemoryView(expected, sizeof(expected)),
                MemoryView(buffer, sizeof(expected)));

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, BufferBoundary255) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_boundary255.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });

  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"%*d", 255, 1), 255);
  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[256] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer), file), size_t(255));

  char expected[255];
  for (size_t i = 0; i < 254; ++i)
    expected[i] = ' ';
  expected[254] = '1';

  EXPECT_MEM_EQ(MemoryView(expected, sizeof(expected)),
                MemoryView(buffer, sizeof(expected)));
  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, BufferBoundary256) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_boundary256.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });

  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"%*d", 256, 1), 256);
  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[257] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer), file), size_t(256));

  char expected[256];
  for (size_t i = 0; i < 255; ++i)
    expected[i] = ' ';
  expected[255] = '1';

  EXPECT_MEM_EQ(MemoryView(expected, sizeof(expected)),
                MemoryView(buffer, sizeof(expected)));
  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, BufferBoundary257) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_boundary257.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });

  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"%*d", 257, 1), 257);
  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[258] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer), file), size_t(257));

  char expected[257];
  for (size_t i = 0; i < 256; ++i)
    expected[i] = ' ';
  expected[256] = '1';

  EXPECT_MEM_EQ(MemoryView(expected, sizeof(expected)),
                MemoryView(buffer, sizeof(expected)));
  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, ReadOnlyStream) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_readonly.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);
  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  ASSERT_ERRNO_SUCCESS();

  EXPECT_THAT(call_vfwprintf(file, L"Hello"), Fails(EBADF));

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, ByteModeFailure) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_bytemode.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_LT(printf_test::fwide(file, -1), 0);

  EXPECT_THAT(call_vfwprintf(file, L"Hello"), Fails(EINVAL));
  EXPECT_LT(printf_test::fwide(file, 0), 0);
#ifndef LIBC_COPT_STDIO_USE_SYSTEM_FILE
  EXPECT_NE(printf_test::ferror(file), 0);
#endif

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, EncodingError) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_encoding.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  ASSERT_ERRNO_SUCCESS();

  EXPECT_THAT(call_vfwprintf(file, L"%lc", WEOF), Fails(EILSEQ));

  ASSERT_EQ(close_and_reset(file), 0);
}

// These encoding errors depend on the internal FILE implementation.
#if WCHAR_MAX > 0xFFFF && !defined(LIBC_COPT_STDIO_USE_SYSTEM_FILE)
TEST_F(LlvmLibcVFWPrintfTest, FileEncodingError) {
  const auto FILENAME =
      libc_make_test_file_path("vfwprintf_file_encoding.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  const wchar_t format[] = {static_cast<wchar_t>(0x110000), L'\0'};

  EXPECT_THAT(call_vfwprintf(file, format), Fails(EILSEQ));
  EXPECT_NE(printf_test::ferror(file), 0);

  ASSERT_EQ(close_and_reset(file), 0);
}
#endif

#if !defined(LIBC_COPT_PRINTF_DISABLE_FLOAT)
TEST_F(LlvmLibcVFWPrintfTest, FloatConv) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_float.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"%.2f %.1e %.3g", 1.25, 2.0, 3.5), 16);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[64] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file),
            size_t(16));
  EXPECT_STREQ(buffer, "1.25 2.0e+00 3.5");

  ASSERT_EQ(close_and_reset(file), 0);
}
#endif

TEST_F(LlvmLibcVFWPrintfTest, RepeatedWrites) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_repeated.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"%ls", L"Hello"), 5);
  EXPECT_EQ(call_vfwprintf(file, L" "), 1);
  EXPECT_EQ(call_vfwprintf(file, L"%ls", L"LLVM"), 4);
  EXPECT_EQ(call_vfwprintf(file, L" %d", 123), 4);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[32] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file),
            size_t(14));
  EXPECT_STREQ(buffer, "Hello LLVM 123");

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, AlreadyWideOriented) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_wide.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_GT(printf_test::fwide(file, 1), 0);
  EXPECT_EQ(call_vfwprintf(file, L"%d", 123), 3);
  EXPECT_GT(printf_test::fwide(file, 0), 0);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[8] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file), size_t(3));
  EXPECT_STREQ(buffer, "123");

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, OverflowWriteFailure) {
  const auto FILENAME =
      libc_make_test_file_path("vfwprintf_overflow_error.test");

  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);
  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  ASSERT_ERRNO_SUCCESS();

  EXPECT_THAT(call_vfwprintf(file, L"%1024d", 1), Fails(EBADF));

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, DynamicWidthAndPrecision) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_dynamic.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"%*.*ls", 8, 3, L"LLVM"), 8);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[16] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file), size_t(8));
  EXPECT_STREQ(buffer, "     LLV");

  ASSERT_EQ(close_and_reset(file), 0);
}

TEST_F(LlvmLibcVFWPrintfTest, EmbeddedNullCharacter) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_null.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"A%lcB", static_cast<wint_t>(0)), 3);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[4] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer), file), size_t(3));

  EXPECT_EQ(buffer[0], 'A');
  EXPECT_EQ(buffer[1], '\0');
  EXPECT_EQ(buffer[2], 'B');

  ASSERT_EQ(close_and_reset(file), 0);
}

#if WCHAR_MAX > 0xFFFF
TEST_F(LlvmLibcVFWPrintfTest, FourByteUTF8) {
#ifdef LIBC_COPT_STDIO_USE_SYSTEM_FILE
  printf_test::ScopedUTF8Locale utf8_locale;
  ASSERT_TRUE(utf8_locale.valid());
#endif

  const auto FILENAME = libc_make_test_file_path("vfwprintf_utf8_4.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_EQ(call_vfwprintf(file, L"\U00010348"), 1);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[8] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file), size_t(4));
  EXPECT_STREQ(buffer, "\xF0\x90\x8D\x88");

  ASSERT_EQ(close_and_reset(file), 0);
}
#endif

#if !defined(LIBC_COPT_PRINTF_DISABLE_WRITE_INT)
TEST_F(LlvmLibcVFWPrintfTest, WriteIntConversion) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_writeint.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  int count = -1;

  EXPECT_EQ(call_vfwprintf(file, L"abc%n def", &count), 7);
  EXPECT_EQ(count, 3);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[16] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file), size_t(7));
  EXPECT_STREQ(buffer, "abc def");

  ASSERT_EQ(close_and_reset(file), 0);
}
#endif

// These encoding errors depend on the internal FILE implementation.
#if WCHAR_MAX > 0xFFFF && !defined(LIBC_COPT_STDIO_USE_SYSTEM_FILE)
TEST_F(LlvmLibcVFWPrintfTest, WriteAfterEncodingError) {
  const auto FILENAME =
      libc_make_test_file_path("vfwprintf_existing_error.test");

  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  const wchar_t invalid_format[] = {static_cast<wchar_t>(0x110000), L'\0'};

  EXPECT_THAT(call_vfwprintf(file, invalid_format), Fails(EILSEQ));

  EXPECT_NE(printf_test::ferror(file), 0);

  EXPECT_EQ(call_vfwprintf(file, L"Hello"), 5);

  // A successful write does not clear the existing error indicator.
  EXPECT_NE(printf_test::ferror(file), 0);

  ASSERT_EQ(close_and_reset(file), 0);

  file = printf_test::fopen(FILENAME, "r");
  ASSERT_NE(file, nullptr);

  char buffer[16] = {};
  ASSERT_EQ(printf_test::fread(buffer, 1, sizeof(buffer) - 1, file), size_t(5));

  EXPECT_STREQ(buffer, "Hello");

  ASSERT_EQ(close_and_reset(file), 0);
}
#endif

#if defined(LIBC_ADD_NULL_CHECKS)
TEST_F(LlvmLibcVFWPrintfTest, NullStream) {
  EXPECT_DEATH([] { call_vfwprintf(nullptr, L"Hello"); }, WITH_SIGNAL(-1));
}

TEST_F(LlvmLibcVFWPrintfTest, NullFormat) {
  const auto FILENAME = libc_make_test_file_path("vfwprintf_null_format.test");
  scope_exit remove_file([&] { (void)printf_test::remove(FILENAME); });
  ::FILE *file = printf_test::fopen(FILENAME, "w");
  scope_exit close_file([&] {
    if (file)
      (void)printf_test::fclose(file);
  });
  ASSERT_NE(file, nullptr);

  EXPECT_DEATH([file] { call_vfwprintf(file, nullptr); }, WITH_SIGNAL(-1));

  ASSERT_EQ(close_and_reset(file), 0);
}
#endif // LIBC_ADD_NULL_CHECKS
