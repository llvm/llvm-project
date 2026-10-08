//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for StringConverter class
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/types/char16_t.h"
#include "hdr/types/char8_t.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/wchar/mbstate.h"
#include "src/__support/wchar/string_converter.h"
#include "src/__support/wchar/utf16_mode.h"
#include "test/UnitTest/Test.h"

#if defined(LIBC_TYPES_WCHAR_T_IS_UTF16) &&                                    \
    LIBC_COPT_WCHAR_UTF16_MODE != LIBC_WCHAR_UTF16_MODE_UCS2
using TestCharTypesUTF16 = LIBC_NAMESPACE::testing::Types<char16_t, wchar_t>;
#else
using TestCharTypesUTF16 = LIBC_NAMESPACE::testing::Types<char16_t>;
#endif

template <typename T>
class LlvmLibcStringConverterTest : public LIBC_NAMESPACE::testing::Test {};
TYPED_TEST_SUITE(LlvmLibcStringConverterTest, TestCharTypesUTF16);

TYPED_TEST(LlvmLibcStringConverterTest, UTF8To16) {
  using CharType16 = TypeParam;

  // first 4 bytes are clown emoji (🤡)
  // next 3 bytes are sigma symbol (∑)
  // next 2 bytes are y with diaeresis (ÿ)
  // last byte is the letter A
  const char *src = "\xF0\x9F\xA4\xA1\xE2\x88\x91\xC3\xBF\x41";
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<char8_t> sc(
      reinterpret_cast<const char8_t *>(src), &state, SIZE_MAX);

  auto res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xd83e);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xdd21);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x2211);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 7);

  res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xff);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 9);

  res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x41);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 10);

  res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 11);

  res = sc.pop<CharType16>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error(), -1);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 11);
}

TYPED_TEST(LlvmLibcStringConverterTest, UTF16To8) {
  using CharType16 = TypeParam;

  // clown emoji, sigma symbol, y with diaeresis, letter A
  const CharType16 src[] = {
      static_cast<CharType16>(0xd83e), static_cast<CharType16>(0xdd21),
      static_cast<CharType16>(0x2211), static_cast<CharType16>(0xff),
      static_cast<CharType16>(0x41),   static_cast<CharType16>(0x0)};
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<CharType16> sc(src, &state,
                                                           SIZE_MAX);

  auto res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xF0);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x9F);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA4);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA1);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  // end of clown emoji, sigma symbol begins
  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xE2);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 3);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x88);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 3);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x91);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 3);

  // end of sigma symbol, y with diaeresis begins
  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xC3);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xBF);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  // end of y with diaeresis, letter A begins
  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x41);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 5);

  // null byte
  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 6);

  res = sc.template pop<char8_t>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error(), -1);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 6);
}

TYPED_TEST(LlvmLibcStringConverterTest, UTF16To8PartialRead) {
  using CharType16 = TypeParam;

  const CharType16 src[] = {
      static_cast<CharType16>(0xd83e), static_cast<CharType16>(0xdd21),
      static_cast<CharType16>(0x2211),
      static_cast<CharType16>(0x0)}; // clown emoji, sigma symbol
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<CharType16> sc(src, &state,
                                                           SIZE_MAX, 2);

  auto res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xF0);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x9F);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA4);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA1);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  // can only read 2 characters from source string, so error on next pop
  res = sc.template pop<char8_t>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(res.error(), -1);
}

TYPED_TEST(LlvmLibcStringConverterTest, UTF8To16PartialRead) {
  using CharType16 = TypeParam;

  // first 4 bytes are clown emoji, then next 3 are sigma symbol
  const char *src = "\xF0\x9F\xA4\xA1\xE2\x88\x91";
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<char8_t> sc(
      reinterpret_cast<const char8_t *>(src), &state, SIZE_MAX, 5);

  auto res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xd83e);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xdd21);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.error()), -1);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 5);
}

TYPED_TEST(LlvmLibcStringConverterTest, UTF16To8ErrorHandling) {
  using CharType16 = TypeParam;

  const CharType16 src[] = {
      static_cast<CharType16>(0xd83e), static_cast<CharType16>(0xdd21),
      static_cast<CharType16>(0xdc00),
      static_cast<CharType16>(0x0)}; // clown emoji, invalid utf16
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<CharType16> sc(src, &state,
                                                           SIZE_MAX);

  auto res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xF0);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x9F);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA4);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA1);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.error()), EILSEQ);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);
}

TYPED_TEST(LlvmLibcStringConverterTest, UTF8To16ErrorHandling) {
  using CharType16 = TypeParam;

  // first 4 bytes are clown emoji (🤡)
  // next 3 form an invalid character
  const char *src = "\xF0\x9F\xA4\xA1\x90\x88\x30";
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<char8_t> sc(
      reinterpret_cast<const char8_t *>(src), &state, SIZE_MAX);

  auto res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xd83e);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xdd21);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.error()), EILSEQ);
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);
}

TYPED_TEST(LlvmLibcStringConverterTest, InvalidCharacterOutsideBounds) {
  using CharType16 = TypeParam;

  // if an invalid character exists in the source string but we don't have space
  // to write it, we should return a "stop converting" error rather than an
  // invalid character error

  // first 4 bytes are clown emoji (🤡)
  // next 3 form an invalid character
  const char *src1 = "\xF0\x9F\xA4\xA1\x90\x88\x30";
  LIBC_NAMESPACE::internal::mbstate ps1;
  LIBC_NAMESPACE::internal::StringConverter<char8_t> sc1(
      reinterpret_cast<const char8_t *>(src1), &ps1, 2);

  auto res1 = sc1.pop<CharType16>();
  ASSERT_TRUE(res1.has_value());
  ASSERT_EQ(static_cast<int>(res1.value()), 0xd83e);
  ASSERT_EQ(static_cast<int>(sc1.getSourceIndex()), 4);

  res1 = sc1.pop<CharType16>();
  ASSERT_TRUE(res1.has_value());
  ASSERT_EQ(static_cast<int>(res1.value()), 0xdd21);
  ASSERT_EQ(static_cast<int>(sc1.getSourceIndex()), 4);

  res1 = sc1.pop<CharType16>();
  ASSERT_FALSE(res1.has_value());
  // no space to write error NOT invalid character error (EILSEQ)
  ASSERT_EQ(static_cast<int>(res1.error()), -1);
  ASSERT_EQ(static_cast<int>(sc1.getSourceIndex()), 4);

  const CharType16 src2[] = {
      static_cast<CharType16>(0xd83e), static_cast<CharType16>(0xdd21),
      static_cast<CharType16>(0xdc00),
      static_cast<CharType16>(0x0)}; // clown emoji, invalid utf16
  LIBC_NAMESPACE::internal::mbstate ps2;
  LIBC_NAMESPACE::internal::StringConverter<CharType16> sc2(src2, &ps2, 4);

  auto res2 = sc2.template pop<char8_t>();
  ASSERT_TRUE(res2.has_value());
  ASSERT_EQ(static_cast<int>(res2.value()), 0xF0);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 2);

  res2 = sc2.template pop<char8_t>();
  ASSERT_TRUE(res2.has_value());
  ASSERT_EQ(static_cast<int>(res2.value()), 0x9F);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 2);

  res2 = sc2.template pop<char8_t>();
  ASSERT_TRUE(res2.has_value());
  ASSERT_EQ(static_cast<int>(res2.value()), 0xA4);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 2);

  res2 = sc2.template pop<char8_t>();
  ASSERT_TRUE(res2.has_value());
  ASSERT_EQ(static_cast<int>(res2.value()), 0xA1);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 2);

  res2 = sc2.template pop<char8_t>();
  ASSERT_FALSE(res2.has_value());
  // no space to write error NOT invalid character error (EILSEQ)
  ASSERT_EQ(static_cast<int>(res2.error()), -1);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 2);
}

TYPED_TEST(LlvmLibcStringConverterTest, MultipleStringConverters16To8) {
  using CharType16 = TypeParam;

  /*
  We do NOT test partially popping a character and expecting the next
  StringConverter to continue where we left off. This is not expected to work
  and considered invalid.
  */
  const CharType16 src[] = {
      static_cast<CharType16>(0xd83e), static_cast<CharType16>(0xdd21),
      static_cast<CharType16>(0xff),
      static_cast<CharType16>(0x0)}; // clown emoji, y with diaeresis (ÿ)
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<CharType16> sc1(src, &state,
                                                            SIZE_MAX, 2);

  auto res = sc1.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xF0);
  ASSERT_EQ(static_cast<int>(sc1.getSourceIndex()), 2);

  res = sc1.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x9F);
  ASSERT_EQ(static_cast<int>(sc1.getSourceIndex()), 2);

  res = sc1.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA4);
  ASSERT_EQ(static_cast<int>(sc1.getSourceIndex()), 2);

  res = sc1.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA1);
  ASSERT_EQ(static_cast<int>(sc1.getSourceIndex()), 2);

  // sc2 should pick up where sc1 left off and continue the conversion
  LIBC_NAMESPACE::internal::StringConverter<CharType16> sc2(
      src + sc1.getSourceIndex(), &state, SIZE_MAX, 1);

  res = sc2.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xC3);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 1);

  res = sc2.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xBF);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 1);
}

TYPED_TEST(LlvmLibcStringConverterTest, MultipleStringConverters8To16) {
  using CharType16 = TypeParam;

  const char *src = "\xF0\x9F\xA4\xA1"; // clown emoji
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<char8_t> sc1(
      reinterpret_cast<const char8_t *>(src), &state, SIZE_MAX, 2);

  auto res = sc1.pop<CharType16>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.error()), -1);
  ASSERT_EQ(static_cast<int>(sc1.getSourceIndex()), 2);

  // sc2 should pick up where sc1 left off and continue the conversion
  LIBC_NAMESPACE::internal::StringConverter<char8_t> sc2(
      reinterpret_cast<const char8_t *>(src) + sc1.getSourceIndex(), &state,
      SIZE_MAX, 3);

  res = sc2.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xd83e);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 2);

  res = sc2.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xdd21);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 2);

  res = sc2.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 3);
}

TYPED_TEST(LlvmLibcStringConverterTest, DestLimitUTF8To16) {
  using CharType16 = TypeParam;

  const char *src = "\xF0\x9F\xA4\xA1\xF0\x9F\xA4\xA1"; // 2 clown emojis
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<char8_t> sc(
      reinterpret_cast<const char8_t *>(src), &state, 2);

  auto res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>(); // no space to pop this into
  ASSERT_FALSE(res.has_value());
}

TYPED_TEST(LlvmLibcStringConverterTest, DestLimitUTF16To8) {
  using CharType16 = TypeParam;

  const CharType16 src[] = {static_cast<CharType16>(0xd83e),
                            static_cast<CharType16>(0xdd21),
                            static_cast<CharType16>(0xd83e),
                            static_cast<CharType16>(0xdd21)}; // 2 clown emojis
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<CharType16> sc(src, &state, 5);

  auto res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);

  res = sc.template pop<char8_t>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 2);
}

// The above tests concern situations that have equivalents in UTF-32
// The below tests concern situations that are unique to UTF-16, mainly when
// surrogate pairs are truncated by length limits

TYPED_TEST(LlvmLibcStringConverterTest, DestLimitSurrogateTruncateUTF8To16) {
  using CharType16 = TypeParam;

  const char *src = "\xF0\x9F\xA4\xA1\xF0\x9F\xA4\xA1"; // 2 clown emojis
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<char8_t> sc(
      reinterpret_cast<const char8_t *>(src), &state, 3);

  auto res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);

  res = sc.pop<CharType16>(); // no space to pop the lower surrogate into
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(static_cast<int>(sc.getSourceIndex()), 4);
}

TYPED_TEST(LlvmLibcStringConverterTest, SrcLimitSurrogateTruncateUTF16To8) {
  using CharType16 = TypeParam;

  const CharType16 src[] = {
      static_cast<CharType16>(0xd83e), static_cast<CharType16>(0xdd21),
      static_cast<CharType16>(0x41), static_cast<CharType16>(0x0)};
  LIBC_NAMESPACE::internal::mbstate state;
  LIBC_NAMESPACE::internal::StringConverter<CharType16> sc1(src, &state,
                                                            SIZE_MAX, 1);

  auto res = sc1.template pop<char8_t>();
  ASSERT_FALSE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.error()), -1);
  ASSERT_EQ(static_cast<int>(sc1.getSourceIndex()), 1);

  // sc2 should pick up where sc1 left off and continue the conversion
  LIBC_NAMESPACE::internal::StringConverter<CharType16> sc2(
      src + sc1.getSourceIndex(), &state, SIZE_MAX, 3);

  res = sc2.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xF0);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 1);

  res = sc2.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0x9F);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 1);

  res = sc2.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA4);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 1);

  res = sc2.template pop<char8_t>();
  ASSERT_TRUE(res.has_value());
  ASSERT_EQ(static_cast<int>(res.value()), 0xA1);
  ASSERT_EQ(static_cast<int>(sc2.getSourceIndex()), 1);
}
