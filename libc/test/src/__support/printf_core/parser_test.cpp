//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for the printf parser.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/bit.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/CPP/utility.h"
#include "src/__support/arg_list.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/printf_core/core_structs.h"
#include "src/__support/printf_core/parser.h"

#include <stdarg.h>

#include "test/UnitTest/CharLiteralUtils.h"
#include "test/UnitTest/PrintfMatcher.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::cpp::declval;
using LIBC_NAMESPACE::cpp::string_view;
using LIBC_NAMESPACE::internal::ArgList;
using LIBC_NAMESPACE::printf_core::FormatSection;
using LIBC_NAMESPACE::printf_core::get_ptr;
using LIBC_NAMESPACE::printf_core::set_ptr;

namespace {

template <char Conv, typename PtrT, typename = void>
struct CanSetPtr : LIBC_NAMESPACE::cpp::false_type {};

template <char Conv, typename PtrT>
struct CanSetPtr<Conv, PtrT,
                 LIBC_NAMESPACE::cpp::void_t<decltype(set_ptr<Conv>(
                     declval<FormatSection<char> &>(), declval<PtrT>()))>>
    : LIBC_NAMESPACE::cpp::true_type {};

template <char Conv, typename = void>
struct CanGetPtr : LIBC_NAMESPACE::cpp::false_type {};

template <char Conv>
struct CanGetPtr<Conv, LIBC_NAMESPACE::cpp::void_t<decltype(get_ptr<Conv>(
                           declval<const FormatSection<char> &>()))>>
    : LIBC_NAMESPACE::cpp::true_type {};

static_assert(CanSetPtr<'n', int *>::value);
static_assert(CanSetPtr<'n', void *>::value);
static_assert(CanSetPtr<'n', decltype(nullptr)>::value);
static_assert(!CanSetPtr<'n', const int *>::value);
static_assert(!CanSetPtr<'n', const void *>::value);

static_assert(CanSetPtr<'p', int *>::value);
static_assert(CanSetPtr<'p', const int *>::value);
static_assert(CanSetPtr<'p', const void *>::value);
static_assert(CanSetPtr<'p', decltype(nullptr)>::value);

static_assert(CanSetPtr<'s', char *>::value);
static_assert(CanSetPtr<'s', const char *>::value);
static_assert(CanSetPtr<'s', const void *>::value);
static_assert(CanSetPtr<'s', decltype(nullptr)>::value);

static_assert(!CanSetPtr<'d', void *>::value);
static_assert(!CanSetPtr<'d', const void *>::value);
static_assert(!CanGetPtr<'d'>::value);

static_assert(LIBC_NAMESPACE::cpp::is_same_v<
              decltype(get_ptr<'n'>(declval<const FormatSection<char> &>())),
              void *>);
static_assert(LIBC_NAMESPACE::cpp::is_same_v<
              decltype(get_ptr<'p'>(declval<const FormatSection<char> &>())),
              const void *>);
static_assert(LIBC_NAMESPACE::cpp::is_same_v<
              decltype(get_ptr<'s'>(declval<const FormatSection<char> &>())),
              const void *>);

} // namespace

template <typename CharT> void init(const CharT *__restrict str, ...) {
  va_list vlist;
  va_start(vlist, str);
  ArgList v(vlist);
  va_end(vlist);

  LIBC_NAMESPACE::printf_core::Parser<ArgList, CharT> parser(str, v);
}

template <typename CharT>
void evaluate(LIBC_NAMESPACE::printf_core::FormatSection<CharT> *format_arr,
              const CharT *__restrict str, ...) {
  va_list vlist;
  va_start(vlist, str);
  ArgList v(vlist);
  va_end(vlist);

  LIBC_NAMESPACE::printf_core::Parser<ArgList, CharT> parser(str, v);

  for (auto cur_section = parser.get_next_section();
       !cur_section.raw_string.empty();
       cur_section = parser.get_next_section()) {
    *format_arr = cur_section;
    ++format_arr;
  }
}

#if defined(LIBC_TYPES_WCHAR_T_IS_UTF32)
using TestCharTypes = LIBC_NAMESPACE::testing::Types<char, wchar_t>;
#else
using TestCharTypes = LIBC_NAMESPACE::testing::Types<char>;
#endif

template <typename T>
class LlvmLibcPrintfParserTest : public LIBC_NAMESPACE::testing::Test {};
TYPED_TEST_SUITE(LlvmLibcPrintfParserTest, TestCharTypes);

TYPED_TEST(LlvmLibcPrintfParserTest, Constructor) {
  using CharT = TypeParam;
  init(ENCODED(CharT, "test"), 1, 2);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalRaw) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "test");
  evaluate(format_arr, str);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = false;

  expected.raw_string = {str, 4};

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
  // TODO: add checks that the format_arr after the last one has length 0
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalSimple) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "test %% test");
  evaluate(format_arr, str);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0, expected1,
      expected2;
  expected0.has_conv = false;

  expected0.raw_string = {str, 5};

  ASSERT_PFORMAT_EQ(expected0, format_arr[0]);

  expected1.has_conv = true;

  expected1.raw_string = {str + 5, 2};
  expected1.conv_name = ENCODED(CharT, '%');

  ASSERT_PFORMAT_EQ(expected1, format_arr[1]);

  expected2.has_conv = false;

  expected2.raw_string = {str + 7, 5};

  ASSERT_PFORMAT_EQ(expected2, format_arr[2]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArg) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%d");
  int arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 2};
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalBadArg) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%\0abc");
  int arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = false;
  expected.raw_string = {str, 1};

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArgWithFlags) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%+-0 #d");
  int arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 7};
  expected.flags = static_cast<LIBC_NAMESPACE::printf_core::FormatFlags>(
      LIBC_NAMESPACE::printf_core::FormatFlags::FORCE_SIGN |
      LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED |
      LIBC_NAMESPACE::printf_core::FormatFlags::LEADING_ZEROES |
      LIBC_NAMESPACE::printf_core::FormatFlags::SPACE_PREFIX |
      LIBC_NAMESPACE::printf_core::FormatFlags::ALTERNATE_FORM);
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArgWithWidth) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%12d");
  int arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 4};
  expected.min_width = 12;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArgWithPrecision) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%.34d");
  int arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 5};
  expected.precision = 34;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArgWithTrivialPrecision) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%.d");
  int arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 3};
  expected.precision = 0;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArgWithShortLengthModifier) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%hd");
  int arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 3};
  expected.length_modifier = LIBC_NAMESPACE::printf_core::LengthModifier::h;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArgWithLongLengthModifier) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%lld");
  long long arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 4};
  expected.length_modifier = LIBC_NAMESPACE::printf_core::LengthModifier::ll;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

#ifndef LIBC_COPT_PRINTF_DISABLE_BITINT
TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArgWithBitWidthLengthModifier) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%w32d");
  long long arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 5};
  expected.length_modifier = LIBC_NAMESPACE::printf_core::LengthModifier::w;
  expected.bit_width = 32;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArgWithFastBitWidthLengthModifier) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%wf32d");
  long long arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 6};
  expected.length_modifier = LIBC_NAMESPACE::printf_core::LengthModifier::wf;
  expected.bit_width = 32;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}
#endif // LIBC_COPT_PRINTF_DISABLE_BITINT

TYPED_TEST(LlvmLibcPrintfParserTest, EvalOneArgWithAllOptions) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "% -056.78jd");
  intmax_t arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 11};
  expected.flags = static_cast<LIBC_NAMESPACE::printf_core::FormatFlags>(
      LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED |
      LIBC_NAMESPACE::printf_core::FormatFlags::LEADING_ZEROES |
      LIBC_NAMESPACE::printf_core::FormatFlags::SPACE_PREFIX);
  expected.min_width = 56;
  expected.precision = 78;
  expected.length_modifier = LIBC_NAMESPACE::printf_core::LengthModifier::j;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalThreeArgs) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%d%f%s");
  int arg1 = 12345;
  double arg2 = 123.45;
  const CharT *arg3 = ENCODED(CharT, "12345");
  evaluate(format_arr, str, arg1, arg2, arg3);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0, expected1,
      expected2;
  expected0.has_conv = true;

  expected0.raw_string = {str, 2};
  expected0.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected0.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected0, format_arr[0]);

  expected1.has_conv = true;

  expected1.raw_string = {str + 2, 2};
  expected1.conv_val_raw = LIBC_NAMESPACE::cpp::bit_cast<uint64_t>(arg2);
  expected1.conv_name = ENCODED(CharT, 'f');

  ASSERT_PFORMAT_EQ(expected1, format_arr[1]);

  expected2.has_conv = true;

  expected2.raw_string = {str + 4, 2};
  set_ptr<'s'>(expected2, arg3);

  ASSERT_PFORMAT_EQ(expected2, format_arr[2]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, EvalPointerArg) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%p");
  const int val = 0;
  const void *arg = &val;
  evaluate(format_arr, str, arg);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;
  expected.raw_string = {str, 2};
  set_ptr<'p'>(expected, arg);

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

#ifndef LIBC_COPT_PRINTF_DISABLE_WRITE_INT
TYPED_TEST(LlvmLibcPrintfParserTest, EvalWriteIntArg) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%n");
  int arg = 0;
  evaluate(format_arr, str, &arg);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;
  expected.raw_string = {str, 2};
  set_ptr<'n'>(expected, &arg);

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}
#endif // LIBC_COPT_PRINTF_DISABLE_WRITE_INT

TYPED_TEST(LlvmLibcPrintfParserTest,
           EvalOneArgWithOverflowingWidthAndPrecision) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%-999999999999.999999999999d");
  int arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 28};
  expected.flags = LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED;
  expected.min_width = INT_MAX;
  expected.precision = INT_MAX;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest,
           EvalOneArgWithOverflowingWidthAndPrecisionAsArgs) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%*.*d");
  int arg1 = INT_MIN; // INT_MIN = -2147483648 if int is 32 bits.
  int arg2 = INT_MIN;
  int arg3 = 12345;
  evaluate(format_arr, str, arg1, arg2, arg3);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 5};
  expected.flags = LIBC_NAMESPACE::printf_core::FormatFlags::LEFT_JUSTIFIED;
  expected.min_width = INT_MAX;
  expected.precision = arg2;
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg3);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

#ifndef LIBC_COPT_PRINTF_DISABLE_INDEX_MODE

TYPED_TEST(LlvmLibcPrintfParserTest, IndexModeOneArg) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%1$d");
  int arg1 = 12345;
  evaluate(format_arr, str, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
  expected.has_conv = true;

  expected.raw_string = {str, 4};
  expected.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected, format_arr[0]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, IndexModeThreeArgsSequential) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%1$d%2$f%3$s");
  int arg1 = 12345;
  double arg2 = 123.45;
  const CharT *arg3 = ENCODED(CharT, "12345");
  evaluate(format_arr, str, arg1, arg2, arg3);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0, expected1,
      expected2;
  expected0.has_conv = true;

  expected0.raw_string = {str, 4};
  expected0.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected0.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected0, format_arr[0]);

  expected1.has_conv = true;

  expected1.raw_string = {str + 4, 4};
  expected1.conv_val_raw = LIBC_NAMESPACE::cpp::bit_cast<uint64_t>(arg2);
  expected1.conv_name = ENCODED(CharT, 'f');

  ASSERT_PFORMAT_EQ(expected1, format_arr[1]);

  expected2.has_conv = true;

  expected2.raw_string = {str + 8, 4};
  set_ptr<'s'>(expected2, arg3);

  ASSERT_PFORMAT_EQ(expected2, format_arr[2]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, IndexModeThreeArgsReverse) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%3$d%2$f%1$s");
  int arg1 = 12345;
  double arg2 = 123.45;
  const CharT *arg3 = ENCODED(CharT, "12345");
  evaluate(format_arr, str, arg3, arg2, arg1);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0, expected1,
      expected2;
  expected0.has_conv = true;

  expected0.raw_string = {str, 4};
  expected0.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected0.conv_name = ENCODED(CharT, 'd');

  ASSERT_PFORMAT_EQ(expected0, format_arr[0]);

  expected1.has_conv = true;

  expected1.raw_string = {str + 4, 4};
  expected1.conv_val_raw = LIBC_NAMESPACE::cpp::bit_cast<uint64_t>(arg2);
  expected1.conv_name = ENCODED(CharT, 'f');

  ASSERT_PFORMAT_EQ(expected1, format_arr[1]);

  expected2.has_conv = true;

  expected2.raw_string = {str + 8, 4};
  set_ptr<'s'>(expected2, arg3);

  ASSERT_PFORMAT_EQ(expected2, format_arr[2]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, IndexModePointerArg) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%2$p%1$d");
  int arg1 = 123;
  const int val = 0;
  const void *arg2 = &val;
  evaluate(format_arr, str, arg1, arg2);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0, expected1;
  expected0.has_conv = true;
  expected0.raw_string = {str, 4};
  set_ptr<'p'>(expected0, arg2);
  ASSERT_PFORMAT_EQ(expected0, format_arr[0]);

  expected1.has_conv = true;
  expected1.raw_string = {str + 4, 4};
  expected1.conv_val_raw = arg1;
  expected1.conv_name = ENCODED(CharT, 'd');
  ASSERT_PFORMAT_EQ(expected1, format_arr[1]);
}

#ifndef LIBC_COPT_PRINTF_DISABLE_WRITE_INT
TYPED_TEST(LlvmLibcPrintfParserTest, IndexModeWriteIntArg) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%2$n%1$d");
  int arg1 = 123;
  int arg2 = 0;
  evaluate(format_arr, str, arg1, &arg2);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0, expected1;
  expected0.has_conv = true;
  expected0.raw_string = {str, 4};
  set_ptr<'n'>(expected0, &arg2);
  ASSERT_PFORMAT_EQ(expected0, format_arr[0]);

  expected1.has_conv = true;
  expected1.raw_string = {str + 4, 4};
  expected1.conv_val_raw = arg1;
  expected1.conv_name = ENCODED(CharT, 'd');
  ASSERT_PFORMAT_EQ(expected1, format_arr[1]);
}
#endif // LIBC_COPT_PRINTF_DISABLE_WRITE_INT

TYPED_TEST(LlvmLibcPrintfParserTest, IndexModePointerGapCheck) {
  using CharT = TypeParam;
  const int val = 0;
  const void *ptr = &val;

  {
    LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
    const CharT *str = ENCODED(CharT, "%2$p");
    evaluate(format_arr, str, 1, ptr);

    LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
    expected.has_conv = false;
    expected.raw_string = {str, 4};
    ASSERT_PFORMAT_EQ(expected, format_arr[0]);
  }

  {
    LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
    const CharT *str = ENCODED(CharT, "%1$*3$p");
    evaluate(format_arr, str, ptr, 0, 8);

    LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
    expected.has_conv = false;
    expected.raw_string = {str, 7};
    ASSERT_PFORMAT_EQ(expected, format_arr[0]);
  }
}

TYPED_TEST(LlvmLibcPrintfParserTest, IndexModeTenArgsRandom) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str =
      ENCODED(CharT, "%6$d%3$d%7$d%2$d%8$d%1$d%4$d%9$d%5$d%10$d");
  int args[10] = {6, 4, 2, 7, 9, 1, 3, 5, 8, 10};
  evaluate(format_arr, str, args[0], args[1], args[2], args[3], args[4],
           args[5], args[6], args[7], args[8], args[9]);

  for (size_t i = 0; i < 10; ++i) {
    LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected;
    expected.has_conv = true;

    expected.raw_string = {str + (4 * i),
                           static_cast<size_t>(4 + (i >= 9 ? 1 : 0))};
    expected.conv_val_raw = i + 1;
    expected.conv_name = ENCODED(CharT, 'd');
    EXPECT_PFORMAT_EQ(expected, format_arr[i]);
  }
}

TYPED_TEST(LlvmLibcPrintfParserTest, IndexModeComplexParsing) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str =
      ENCODED(CharT, "normal text %3$llu %% %2$ *4$f %2$ .*4$f %1$1.1c");
  CharT arg1 = ENCODED(CharT, '1');
  double arg2 = 123.45;
  unsigned long long arg3 = 12345;
  int arg4 = 10;
  evaluate(format_arr, str, arg1, arg2, arg3, arg4);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0, expected1,
      expected2, expected3, expected4, expected5, expected6, expected7,
      expected8, expected9;

  expected0.has_conv = false;

  expected0.raw_string = {str, 12};

  EXPECT_PFORMAT_EQ(expected0, format_arr[0]);

  expected1.has_conv = true;

  expected1.raw_string = {str + 12, 6};
  expected1.length_modifier = LIBC_NAMESPACE::printf_core::LengthModifier::ll;
  expected1.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg3);
  expected1.conv_name = ENCODED(CharT, 'u');

  EXPECT_PFORMAT_EQ(expected1, format_arr[1]);

  expected2.has_conv = false;

  expected2.raw_string = {str + 18, 1};

  EXPECT_PFORMAT_EQ(expected2, format_arr[2]);

  expected3.has_conv = true;

  expected3.raw_string = {str + 19, 2};
  expected3.conv_name = ENCODED(CharT, '%');

  EXPECT_PFORMAT_EQ(expected3, format_arr[3]);

  expected4.has_conv = false;

  expected4.raw_string = {str + 21, 1};

  EXPECT_PFORMAT_EQ(expected4, format_arr[4]);

  expected5.has_conv = true;

  expected5.raw_string = {str + 22, 8};
  expected5.flags = LIBC_NAMESPACE::printf_core::FormatFlags::SPACE_PREFIX;
  expected5.min_width = arg4;
  expected5.conv_val_raw = LIBC_NAMESPACE::cpp::bit_cast<uint64_t>(arg2);
  expected5.conv_name = ENCODED(CharT, 'f');

  EXPECT_PFORMAT_EQ(expected5, format_arr[5]);

  expected6.has_conv = false;

  expected6.raw_string = {str + 30, 1};

  EXPECT_PFORMAT_EQ(expected6, format_arr[6]);

  expected7.has_conv = true;

  expected7.raw_string = {str + 31, 9};
  expected7.flags = LIBC_NAMESPACE::printf_core::FormatFlags::SPACE_PREFIX;
  expected7.precision = arg4;
  expected7.conv_val_raw = LIBC_NAMESPACE::cpp::bit_cast<uint64_t>(arg2);
  expected7.conv_name = ENCODED(CharT, 'f');

  EXPECT_PFORMAT_EQ(expected7, format_arr[7]);

  expected8.has_conv = false;

  expected8.raw_string = {str + 40, 1};

  EXPECT_PFORMAT_EQ(expected8, format_arr[8]);

  expected9.has_conv = true;

  expected9.raw_string = {str + 41, 7};
  expected9.min_width = 1;
  expected9.precision = 1;
  expected9.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected9.conv_name = ENCODED(CharT, 'c');

  EXPECT_PFORMAT_EQ(expected9, format_arr[9]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, IndexModeGapCheck) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%1$d%2$d%4$d");
  int arg1 = 1;
  int arg2 = 2;
  int arg3 = 3;
  int arg4 = 4;

  evaluate(format_arr, str, arg1, arg2, arg3, arg4);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0, expected1,
      expected2;

  expected0.has_conv = true;
  expected0.raw_string = {str, 4};
  expected0.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg1);
  expected0.conv_name = ENCODED(CharT, 'd');

  EXPECT_PFORMAT_EQ(expected0, format_arr[0]);

  expected1.has_conv = true;
  expected1.raw_string = {str + 4, 4};
  expected1.conv_val_raw =
      static_cast<LIBC_NAMESPACE::fputil::FPBits<double>::StorageType>(arg2);
  expected1.conv_name = ENCODED(CharT, 'd');

  EXPECT_PFORMAT_EQ(expected1, format_arr[1]);

  expected2.has_conv = false;
  expected2.raw_string = {str + 8, 4};

  EXPECT_PFORMAT_EQ(expected2, format_arr[2]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, IndexModeTrailingPercentCrash) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];
  const CharT *str = ENCODED(CharT, "%2$d%");
  evaluate(format_arr, str, 1, 2);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0, expected1;
  expected0.has_conv = false;

  expected0.raw_string = {str, 4};
  EXPECT_PFORMAT_EQ(expected0, format_arr[0]);

  expected1.has_conv = false;

  expected1.raw_string = {str + 4, 1};
  EXPECT_PFORMAT_EQ(expected1, format_arr[1]);
}

TYPED_TEST(LlvmLibcPrintfParserTest, DoublePercentIsAllowedInvalidIndex) {
  using CharT = TypeParam;
  LIBC_NAMESPACE::printf_core::FormatSection<CharT> format_arr[10];

  // Normally this conversion specifier would be raw (due to having a width
  // defined as an invalid argument) but since it's a % conversion it's allowed
  // by this specific parser. Any % conversion that is not just "%%" is
  // undefined, so this is implementation-specific behavior.
  // The goal is to be consistent. A conversion specifier of "%L%" is also
  // undefined, but is traditionally displayed as just "%". "%2%" is also
  // displayed as "%", even though if the width was respected it should be " %".
  // Finally, "%*%" traditionally is displayed as "%" but also traditionally
  // consumes an argument, since the * consumes an integer. Therefore, having
  // "%*2$%" display as "%" is consistent with other printf behavior.
  const CharT *str = ENCODED(CharT, "%*2$%");

  evaluate(format_arr, str, 1, 2);

  LIBC_NAMESPACE::printf_core::FormatSection<CharT> expected0;
  expected0.has_conv = true;

  expected0.raw_string = str;
  expected0.conv_name = ENCODED(CharT, '%');
  EXPECT_PFORMAT_EQ(expected0, format_arr[0]);
}

#endif // LIBC_COPT_PRINTF_DISABLE_INDEX_MODE

TYPED_TEST(LlvmLibcPrintfParserTest, FormatSectionPointerAccessorsAndEquality) {
  using CharT = TypeParam;
  int n1 = 0;
  int n2 = 0;
  const int p1 = 1;
  const int p2 = 2;
  const CharT *s1 = ENCODED(CharT, "abc");
  const CharT *s2 = ENCODED(CharT, "xyz");

  FormatSection<CharT> a = {};
  FormatSection<CharT> b = {};
  a.has_conv = true;
  b.has_conv = true;

  set_ptr<'n'>(a, &n1);
  set_ptr<'n'>(b, &n1);
  EXPECT_EQ(get_ptr<'n'>(a), static_cast<void *>(&n1));
  EXPECT_PFORMAT_EQ(a, b);
  set_ptr<'n'>(b, &n2);
  EXPECT_FALSE(a == b);

  set_ptr<'p'>(a, &p1);
  set_ptr<'p'>(b, &p1);
  EXPECT_EQ(get_ptr<'p'>(a), static_cast<const void *>(&p1));
  EXPECT_PFORMAT_EQ(a, b);
  set_ptr<'p'>(b, &p2);
  EXPECT_FALSE(a == b);

  set_ptr<'s'>(a, s1);
  set_ptr<'s'>(b, s1);
  EXPECT_EQ(get_ptr<'s'>(a), static_cast<const void *>(s1));
  EXPECT_PFORMAT_EQ(a, b);
  set_ptr<'s'>(b, s2);
  EXPECT_FALSE(a == b);

  FormatSection<CharT> invalid = {};
  invalid.has_conv = false;
  set_ptr<'p'>(invalid, &p1);
  EXPECT_FALSE(invalid.has_conv);
  EXPECT_EQ(invalid.conv_name, ENCODED(CharT, 'p'));
}
