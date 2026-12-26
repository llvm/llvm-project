//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for the printf converter.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "src/__support/printf_core/converter.h"
#include "src/__support/printf_core/core_structs.h"
#include "src/__support/printf_core/writer.h"

#include "test/UnitTest/CharLiteralUtils.h"
#include "test/UnitTest/Test.h"

namespace {

using LIBC_NAMESPACE::printf_core::FormatSection;
using LIBC_NAMESPACE::printf_core::make_drop_overflow_writer;
using LIBC_NAMESPACE::printf_core::Mode;
using LIBC_NAMESPACE::printf_core::OverflowMode;
using LIBC_NAMESPACE::printf_core::set_ptr;
using LIBC_NAMESPACE::printf_core::WriteBuffer;
using LIBC_NAMESPACE::printf_core::Writer;

#if defined(LIBC_TYPES_WCHAR_T_IS_UTF32) &&                                    \
    !defined(LIBC_COPT_PRINTF_DISABLE_WIDE)
using TestCharTypes = LIBC_NAMESPACE::testing::Types<char, wchar_t>;
#else
using TestCharTypes = LIBC_NAMESPACE::testing::Types<char>;
#endif

template <typename T>
class LlvmLibcTypedPrintfConverterTest : public LIBC_NAMESPACE::testing::Test {
};
TYPED_TEST_SUITE(LlvmLibcTypedPrintfConverterTest, TestCharTypes);

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, SimpleRawConversion) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  FormatSection<CharT> raw_section;
  raw_section.has_conv = false;
  raw_section.raw_string = ENCODED(CharT, "abc");

  LIBC_NAMESPACE::printf_core::convert(&writer, raw_section);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "abc"));
  ASSERT_EQ(writer.get_chars_written(), size_t{3});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, PercentConversion) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  FormatSection<CharT> simple_conv;
  simple_conv.has_conv = true;
  simple_conv.raw_string = ENCODED(CharT, "%%");
  simple_conv.conv_name = ENCODED(CharT, '%');

  LIBC_NAMESPACE::printf_core::convert(&writer, simple_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "%"));
  ASSERT_EQ(writer.get_chars_written(), size_t{1});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, CharConversionSimple) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> simple_conv;
  simple_conv.has_conv = true;
  // If has_conv is true, the raw string is ignored. They are not being parsed
  // and match the actual conversion taking place so that you can compare these
  // tests with other implmentations. The raw strings are completely optional.
  simple_conv.raw_string = ENCODED(CharT, "%c");
  simple_conv.conv_name = ENCODED(CharT, 'c');
  simple_conv.conv_val_raw = 'D';

  LIBC_NAMESPACE::printf_core::convert(&writer, simple_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "D"));
  ASSERT_EQ(writer.get_chars_written(), size_t{1});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, CharConversionRightJustified) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> right_justified_conv;
  right_justified_conv.has_conv = true;
  right_justified_conv.raw_string = ENCODED(CharT, "%4c");
  right_justified_conv.conv_name = ENCODED(CharT, 'c');
  right_justified_conv.min_width = 4;
  right_justified_conv.conv_val_raw = 'E';
  LIBC_NAMESPACE::printf_core::convert(&writer, right_justified_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "   E"));
  ASSERT_EQ(writer.get_chars_written(), size_t{4});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, CharConversionLeftJustified) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> left_justified_conv;
  left_justified_conv.has_conv = true;
  left_justified_conv.raw_string = ENCODED(CharT, "%-4c");
  left_justified_conv.conv_name = ENCODED(CharT, 'c');
  left_justified_conv.flags =
      LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED;
  left_justified_conv.min_width = 4;
  left_justified_conv.conv_val_raw = 'F';
  LIBC_NAMESPACE::printf_core::convert(&writer, left_justified_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "F   "));
  ASSERT_EQ(writer.get_chars_written(), size_t{4});
}

#if !defined(LIBC_COPT_PRINTF_DISABLE_WIDE)

TEST(LlvmLibcPrintfConverterTest, CharConversionInvalidAscii) {
  // For *wprintf functions, a "%c" conversion should convert the argument to
  // wchar_t as if by calling btowc(), which is an error for an invalid
  // multibyte sequence of length 1 (i.e. not a valid ASCII value).

  wchar_t str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  FormatSection<wchar_t> invalid_conv;
  invalid_conv.has_conv = true;
  invalid_conv.raw_string = L"%c";
  invalid_conv.conv_name = L'c';
  invalid_conv.conv_val_raw = 128;
  ASSERT_LT(LIBC_NAMESPACE::printf_core::convert(&writer, invalid_conv), 0);
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, WideCharConversionSimple) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> simple_conv;
  simple_conv.has_conv = true;
  // If has_conv is true, the raw string is ignored. They are not being parsed
  // and match the actual conversion taking place so that you can compare these
  // tests with other implmentations. The raw strings are completely optional.
  simple_conv.raw_string = ENCODED(CharT, "%lc");
  simple_conv.length_modifier = LIBC_NAMESPACE::printf_core::LengthModifier::l;
  simple_conv.conv_name = ENCODED(CharT, 'c');
  simple_conv.conv_val_raw = L'D';

  LIBC_NAMESPACE::printf_core::convert(&writer, simple_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "D"));
  ASSERT_EQ(writer.get_chars_written(), size_t{1});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, WideCharConversionRightJustified) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> right_justified_conv;
  right_justified_conv.has_conv = true;
  right_justified_conv.raw_string = ENCODED(CharT, "%4lc");
  right_justified_conv.length_modifier =
      LIBC_NAMESPACE::printf_core::LengthModifier::l;
  right_justified_conv.conv_name = ENCODED(CharT, 'c');
  right_justified_conv.min_width = 4;
  right_justified_conv.conv_val_raw = L'E';
  LIBC_NAMESPACE::printf_core::convert(&writer, right_justified_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "   E"));
  ASSERT_EQ(writer.get_chars_written(), size_t{4});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, WideCharConversionLeftJustified) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> left_justified_conv;
  left_justified_conv.has_conv = true;
  left_justified_conv.raw_string = ENCODED(CharT, "%-4lc");
  left_justified_conv.length_modifier =
      LIBC_NAMESPACE::printf_core::LengthModifier::l;
  left_justified_conv.conv_name = ENCODED(CharT, 'c');
  left_justified_conv.flags =
      LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED;
  left_justified_conv.min_width = 4;
  left_justified_conv.conv_val_raw = L'F';
  LIBC_NAMESPACE::printf_core::convert(&writer, left_justified_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "F   "));
  ASSERT_EQ(writer.get_chars_written(), size_t{4});
}

#endif // !LIBC_COPT_PRINTF_DISABLE_WIDE

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, StringConversionSimple) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  FormatSection<CharT> simple_conv;
  simple_conv.has_conv = true;
  simple_conv.raw_string = ENCODED(CharT, "%s");
  set_ptr<'s'>(simple_conv, "DEF");

  LIBC_NAMESPACE::printf_core::convert(&writer, simple_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "DEF"));
  ASSERT_EQ(writer.get_chars_written(), size_t{3});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, StringConversionPrecisionHigh) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> high_precision_conv;
  high_precision_conv.has_conv = true;
  high_precision_conv.raw_string = ENCODED(CharT, "%.4s");
  high_precision_conv.precision = 4;
  set_ptr<'s'>(high_precision_conv, "456");
  LIBC_NAMESPACE::printf_core::convert(&writer, high_precision_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "456"));
  ASSERT_EQ(writer.get_chars_written(), size_t{3});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, StringConversionPrecisionLow) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> low_precision_conv;
  low_precision_conv.has_conv = true;
  low_precision_conv.raw_string = ENCODED(CharT, "%.2s");
  low_precision_conv.precision = 2;
  set_ptr<'s'>(low_precision_conv, "xyz");
  LIBC_NAMESPACE::printf_core::convert(&writer, low_precision_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "xy"));
  ASSERT_EQ(writer.get_chars_written(), size_t{2});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, StringConversionNoNullTerminator) {
  // When a precision is specified for a %s conversion, the input string does
  // not need to be null-terminated, provided it contains at least as many
  // characters as the specified precision.

  using CharT = TypeParam;
  CharT str[60];
  Writer writer =
      make_drop_overflow_writer(str, sizeof(str) / sizeof(CharT) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  const CharT input[] = {ENCODED(CharT, 'j'), ENCODED(CharT, 'k'),
                         ENCODED(CharT, 'l')};

  FormatSection<CharT> no_null_terminator_conv;
  no_null_terminator_conv.has_conv = true;
  no_null_terminator_conv.raw_string = ENCODED(CharT, "%.3s");
  no_null_terminator_conv.precision = 3;
  if constexpr (LIBC_NAMESPACE::cpp::is_same_v<CharT, wchar_t>) {
    no_null_terminator_conv.length_modifier =
        LIBC_NAMESPACE::printf_core::LengthModifier::l;
  }
  set_ptr<'s'>(no_null_terminator_conv, input);

  LIBC_NAMESPACE::printf_core::convert(&writer, no_null_terminator_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "jkl"));
  ASSERT_EQ(writer.get_chars_written(), size_t{3});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, StringConversionRightJustified) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> right_justified_conv;
  right_justified_conv.has_conv = true;
  right_justified_conv.raw_string = ENCODED(CharT, "%4s");
  right_justified_conv.min_width = 4;
  set_ptr<'s'>(right_justified_conv, "789");
  LIBC_NAMESPACE::printf_core::convert(&writer, right_justified_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, " 789"));
  ASSERT_EQ(writer.get_chars_written(), size_t{4});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, StringConversionLeftJustified) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> left_justified_conv;
  left_justified_conv.has_conv = true;
  left_justified_conv.raw_string = ENCODED(CharT, "%-4s");
  left_justified_conv.flags =
      LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED;
  left_justified_conv.min_width = 4;
  set_ptr<'s'>(left_justified_conv, "ghi");
  LIBC_NAMESPACE::printf_core::convert(&writer, left_justified_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "ghi "));
  ASSERT_EQ(writer.get_chars_written(), size_t{4});
}

#if !defined(LIBC_COPT_PRINTF_DISABLE_WIDE)

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, WideStringConversionSimple) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  FormatSection<CharT> simple_conv;
  simple_conv.has_conv = true;
  simple_conv.raw_string = ENCODED(CharT, "%ls");
  simple_conv.length_modifier = LIBC_NAMESPACE::printf_core::LengthModifier::l;
  set_ptr<'s'>(simple_conv, L"DEF");

  LIBC_NAMESPACE::printf_core::convert(&writer, simple_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "DEF"));
  ASSERT_EQ(writer.get_chars_written(), size_t{3});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest,
           WideStringConversionPrecisionHigh) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> high_precision_conv;
  high_precision_conv.has_conv = true;
  high_precision_conv.raw_string = ENCODED(CharT, "%.4ls");
  high_precision_conv.length_modifier =
      LIBC_NAMESPACE::printf_core::LengthModifier::l;
  high_precision_conv.precision = 4;
  set_ptr<'s'>(high_precision_conv, L"456");
  LIBC_NAMESPACE::printf_core::convert(&writer, high_precision_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "456"));
  ASSERT_EQ(writer.get_chars_written(), size_t{3});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, WideStringConversionPrecisionLow) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> low_precision_conv;
  low_precision_conv.has_conv = true;
  low_precision_conv.raw_string = ENCODED(CharT, "%.2ls");
  low_precision_conv.length_modifier =
      LIBC_NAMESPACE::printf_core::LengthModifier::l;
  low_precision_conv.precision = 2;
  set_ptr<'s'>(low_precision_conv, L"xyz");
  LIBC_NAMESPACE::printf_core::convert(&writer, low_precision_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "xy"));
  ASSERT_EQ(writer.get_chars_written(), size_t{2});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest,
           WideStringConversionRightJustified) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> right_justified_conv;
  right_justified_conv.has_conv = true;
  right_justified_conv.raw_string = ENCODED(CharT, "%4ls");
  right_justified_conv.length_modifier =
      LIBC_NAMESPACE::printf_core::LengthModifier::l;
  right_justified_conv.min_width = 4;
  set_ptr<'s'>(right_justified_conv, L"789");
  LIBC_NAMESPACE::printf_core::convert(&writer, right_justified_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, " 789"));
  ASSERT_EQ(writer.get_chars_written(), size_t{4});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest,
           WideStringConversionLeftJustified) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> left_justified_conv;
  left_justified_conv.has_conv = true;
  left_justified_conv.raw_string = ENCODED(CharT, "%-4ls");
  left_justified_conv.length_modifier =
      LIBC_NAMESPACE::printf_core::LengthModifier::l;
  left_justified_conv.flags =
      LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED;
  left_justified_conv.min_width = 4;
  set_ptr<'s'>(left_justified_conv, L"ghi");
  LIBC_NAMESPACE::printf_core::convert(&writer, left_justified_conv);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "ghi "));
  ASSERT_EQ(writer.get_chars_written(), size_t{4});
}

#endif // !LIBC_COPT_PRINTF_DISABLE_WIDE

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, IntConversionSimple) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> section;
  section.has_conv = true;
  section.raw_string = ENCODED(CharT, "%d");
  section.conv_name = ENCODED(CharT, 'd');
  section.conv_val_raw = 12345;
  LIBC_NAMESPACE::printf_core::convert(&writer, section);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "12345"));
  ASSERT_EQ(writer.get_chars_written(), size_t{5});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, HexConversion) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> section;
  section.has_conv = true;
  section.raw_string = ENCODED(CharT, "%#018x");
  section.conv_name = ENCODED(CharT, 'x');
  section.flags = static_cast<LIBC_NAMESPACE::printf_core::FormatFlags>(
      LIBC_NAMESPACE::printf_core::FormatFlags::ALTERNATE_FORM |
      LIBC_NAMESPACE::printf_core::FormatFlags::LEADING_ZEROES);
  section.min_width = 18;
  section.conv_val_raw = 0x123456ab;
  LIBC_NAMESPACE::printf_core::convert(&writer, section);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');
  ASSERT_STREQ(str, ENCODED(CharT, "0x00000000123456ab"));
  ASSERT_EQ(writer.get_chars_written(), size_t{18});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, BinaryConversion) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();
  FormatSection<CharT> section;
  section.has_conv = true;
  section.raw_string = ENCODED(CharT, "%b");
  section.conv_name = ENCODED(CharT, 'b');
  section.conv_val_raw = 42;
  LIBC_NAMESPACE::printf_core::convert(&writer, section);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');

  ASSERT_STREQ(str, ENCODED(CharT, "101010"));
  ASSERT_EQ(writer.get_chars_written(), size_t{6});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, PointerConversion) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  FormatSection<CharT> section;
  section.has_conv = true;
  section.raw_string = ENCODED(CharT, "%p");
  set_ptr<'p'>(section, reinterpret_cast<const void *>(
                            static_cast<uintptr_t>(0x123456ab)));
  LIBC_NAMESPACE::printf_core::convert(&writer, section);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');
  ASSERT_STREQ(str, ENCODED(CharT, "0x123456ab"));
  ASSERT_EQ(writer.get_chars_written(), size_t{10});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, PointerConversionNullptr) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer =
      make_drop_overflow_writer(str, sizeof(str) / sizeof(CharT) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  FormatSection<CharT> section;
  section.has_conv = true;
  section.raw_string = ENCODED(CharT, "%p");
  set_ptr<'p'>(section, nullptr);
  EXPECT_EQ(LIBC_NAMESPACE::printf_core::convert(&writer, section),
            LIBC_NAMESPACE::printf_core::WRITE_OK);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');
  EXPECT_STREQ(str, ENCODED(CharT, "(nullptr)"));
  EXPECT_EQ(writer.get_chars_written(), size_t{9});
}

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, PointerConversionWithOptions) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer =
      make_drop_overflow_writer(str, sizeof(str) / sizeof(CharT) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  FormatSection<CharT> non_null_section;
  non_null_section.has_conv = true;
  non_null_section.raw_string = ENCODED(CharT, "%-14p");
  non_null_section.flags =
      LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED;
  non_null_section.min_width = 14;
  set_ptr<'p'>(non_null_section, reinterpret_cast<const void *>(
                                     static_cast<uintptr_t>(0x123456ab)));
  EXPECT_EQ(LIBC_NAMESPACE::printf_core::convert(&writer, non_null_section),
            LIBC_NAMESPACE::printf_core::WRITE_OK);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');
  EXPECT_STREQ(str, ENCODED(CharT, "0x123456ab    "));
  EXPECT_EQ(writer.get_chars_written(), size_t{14});

  Writer null_writer =
      make_drop_overflow_writer(str, sizeof(str) / sizeof(CharT) - 1);
  WriteBuffer<CharT> &null_wb = null_writer.get_write_buffer();

  FormatSection<CharT> null_section;
  null_section.has_conv = true;
  null_section.raw_string = ENCODED(CharT, "%-14p");
  null_section.flags = LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED;
  null_section.min_width = 14;
  set_ptr<'p'>(null_section, nullptr);
  EXPECT_EQ(LIBC_NAMESPACE::printf_core::convert(&null_writer, null_section),
            LIBC_NAMESPACE::printf_core::WRITE_OK);

  null_wb.buff[null_wb.buff_cur] = ENCODED(CharT, '\0');
  EXPECT_STREQ(str, ENCODED(CharT, "(nullptr)     "));
  EXPECT_EQ(null_writer.get_chars_written(), size_t{14});
}

#ifndef LIBC_COPT_PRINTF_DISABLE_WRITE_INT
TYPED_TEST(LlvmLibcTypedPrintfConverterTest, WriteIntConversion) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer =
      make_drop_overflow_writer(str, sizeof(str) / sizeof(CharT) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  FormatSection<CharT> raw_section;
  raw_section.has_conv = false;
  raw_section.raw_string = ENCODED(CharT, "abc");
  ASSERT_EQ(LIBC_NAMESPACE::printf_core::convert(&writer, raw_section),
            LIBC_NAMESPACE::printf_core::WRITE_OK);

  int written = -1;
  FormatSection<CharT> write_int_section;
  write_int_section.has_conv = true;
  write_int_section.raw_string = ENCODED(CharT, "%n");
  set_ptr<'n'>(write_int_section, &written);
  EXPECT_EQ(LIBC_NAMESPACE::printf_core::convert(&writer, write_int_section),
            LIBC_NAMESPACE::printf_core::WRITE_OK);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');
  EXPECT_STREQ(str, ENCODED(CharT, "abc"));
  EXPECT_EQ(written, 3);
  EXPECT_EQ(writer.get_chars_written(), size_t{3});
}

#ifndef LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS
TYPED_TEST(LlvmLibcTypedPrintfConverterTest, WriteIntConversionNullptr) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer =
      make_drop_overflow_writer(str, sizeof(str) / sizeof(CharT) - 1);

  FormatSection<CharT> section;
  section.has_conv = true;
  section.raw_string = ENCODED(CharT, "%n");
  set_ptr<'n'>(section, nullptr);
  EXPECT_EQ(LIBC_NAMESPACE::printf_core::convert(&writer, section),
            LIBC_NAMESPACE::printf_core::NULLPTR_WRITE_ERROR);
}
#endif // LIBC_COPT_PRINTF_NO_NULLPTR_CHECKS
#endif // LIBC_COPT_PRINTF_DISABLE_WRITE_INT

#ifndef LIBC_COPT_PRINTF_DISABLE_STRERROR
TYPED_TEST(LlvmLibcTypedPrintfConverterTest, StrerrorConversion) {
  using CharT = TypeParam;
  CharT str[60];

  {
    Writer writer =
        make_drop_overflow_writer(str, sizeof(str) / sizeof(CharT) - 1);
    WriteBuffer<CharT> &wb = writer.get_write_buffer();

    FormatSection<CharT> section;
    section.has_conv = true;
    section.raw_string = ENCODED(CharT, "%m");
    section.conv_name = ENCODED(CharT, 'm');
    section.conv_val_raw = 0;
    EXPECT_EQ(LIBC_NAMESPACE::printf_core::convert(&writer, section),
              LIBC_NAMESPACE::printf_core::WRITE_OK);

    wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');
    EXPECT_STREQ(str, ENCODED(CharT, "Success"));
    EXPECT_EQ(writer.get_chars_written(), size_t{7});
  }

  {
    Writer writer =
        make_drop_overflow_writer(str, sizeof(str) / sizeof(CharT) - 1);
    WriteBuffer<CharT> &wb = writer.get_write_buffer();

    FormatSection<CharT> section;
    section.has_conv = true;
    section.raw_string = ENCODED(CharT, "%#m");
    section.flags = LIBC_NAMESPACE::printf_core::FormatFlags::ALTERNATE_FORM;
    section.conv_name = ENCODED(CharT, 'm');
    section.conv_val_raw = ERANGE;
    EXPECT_EQ(LIBC_NAMESPACE::printf_core::convert(&writer, section),
              LIBC_NAMESPACE::printf_core::WRITE_OK);

    wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');
    EXPECT_STREQ(str, ENCODED(CharT, "ERANGE"));
    EXPECT_EQ(writer.get_chars_written(), size_t{6});
  }

  {
    Writer writer =
        make_drop_overflow_writer(str, sizeof(str) / sizeof(CharT) - 1);
    WriteBuffer<CharT> &wb = writer.get_write_buffer();

    FormatSection<CharT> section;
    section.has_conv = true;
    section.raw_string = ENCODED(CharT, "%#m");
    section.flags = LIBC_NAMESPACE::printf_core::FormatFlags::ALTERNATE_FORM;
    section.conv_name = ENCODED(CharT, 'm');
    section.conv_val_raw = static_cast<uint64_t>(-9999);
    EXPECT_EQ(LIBC_NAMESPACE::printf_core::convert(&writer, section),
              LIBC_NAMESPACE::printf_core::WRITE_OK);

    wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');
    EXPECT_STREQ(str, ENCODED(CharT, "-9999"));
    EXPECT_EQ(writer.get_chars_written(), size_t{5});
  }
}
#endif // LIBC_COPT_PRINTF_DISABLE_STRERROR

TYPED_TEST(LlvmLibcTypedPrintfConverterTest, OctConversion) {
  using CharT = TypeParam;
  CharT str[60];
  Writer writer = make_drop_overflow_writer(str, sizeof(str) - 1);
  WriteBuffer<CharT> &wb = writer.get_write_buffer();

  FormatSection<CharT> section;
  section.has_conv = true;
  section.raw_string = ENCODED(CharT, "%o");
  section.conv_name = ENCODED(CharT, 'o');
  section.conv_val_raw = 01234;
  LIBC_NAMESPACE::printf_core::convert(&writer, section);

  wb.buff[wb.buff_cur] = ENCODED(CharT, '\0');
  ASSERT_STREQ(str, ENCODED(CharT, "1234"));
  ASSERT_EQ(writer.get_chars_written(), size_t{4});
}

} // namespace
