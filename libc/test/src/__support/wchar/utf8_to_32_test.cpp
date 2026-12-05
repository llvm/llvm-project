//===-- Unittests for character_converter utf8->utf32 ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "src/__support/error_or.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/wchar/character_converter.h"
#include "src/__support/wchar/mbstate.h"
#include "test/UnitTest/Test.h"

#if defined(LIBC_TYPES_WCHAR_T_IS_UTF32)
using TestCharTypesUTF32 = LIBC_NAMESPACE::testing::Types<char32_t, wchar_t>;
#else
using TestCharTypesUTF32 = LIBC_NAMESPACE::testing::Types<char32_t>;
#endif

template <typename T>
class LlvmLibcTypedCharacterConverterUTF8To32Test
    : public LIBC_NAMESPACE::testing::Test {};
TYPED_TEST_SUITE(LlvmLibcTypedCharacterConverterUTF8To32Test,
                 TestCharTypesUTF32);

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test, OneByte) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  char ch = 'A';

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  int err = char_conv.push(static_cast<char8_t>(ch));
  auto wch = char_conv.pop<CharType32>();

  ASSERT_EQ(err, 0);
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 65);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test, TwoBytes) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[2] = {static_cast<char>(0xC2),
                      static_cast<char>(0x8E)}; //  car symbol

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_FALSE(char_conv.isPartiallyPopping());
  char_conv.push(static_cast<char8_t>(ch[1]));
  auto wch = char_conv.pop<CharType32>();

  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 142);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test, ThreeBytes) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[3] = {static_cast<char>(0xE2), static_cast<char>(0x88),
                      static_cast<char>(0x91)}; // ∑ sigma symbol

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_FALSE(char_conv.isPartiallyPopping());
  char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_FALSE(char_conv.isPartiallyPopping());
  char_conv.push(static_cast<char8_t>(ch[2]));
  auto wch = char_conv.pop<CharType32>();

  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 8721);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test, FourBytes) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[4] = {static_cast<char>(0xF0), static_cast<char>(0x9F),
                      static_cast<char>(0xA4),
                      static_cast<char>(0xA1)}; // 🤡 clown emoji

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_FALSE(char_conv.isPartiallyPopping());
  char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_FALSE(char_conv.isPartiallyPopping());
  char_conv.push(static_cast<char8_t>(ch[2]));
  ASSERT_FALSE(char_conv.isPartiallyPopping());
  char_conv.push(static_cast<char8_t>(ch[3]));
  auto wch = char_conv.pop<CharType32>();

  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 129313);
}

TEST(LlvmLibcCharacterConverterUTF8To32Test, InvalidByte) {
  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch = static_cast<char>(0x80); // invalid starting bit sequence

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  int err = char_conv.push(static_cast<char8_t>(ch));

  ASSERT_EQ(err, EILSEQ);
}

TEST(LlvmLibcCharacterConverterUTF8To32Test, InvalidMultiByte) {
  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[4] = {
      static_cast<char>(0x80), static_cast<char>(0x00), static_cast<char>(0x80),
      static_cast<char>(0x00)}; // first and third bytes are invalid

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, EILSEQ);
  err = char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_EQ(err, 0);
  // Prev byte was single byte so trying to push another should error.
  err = char_conv.push(static_cast<char8_t>(ch[2]));
  ASSERT_EQ(err, EILSEQ);
  err = char_conv.push(static_cast<char8_t>(ch[3]));
  ASSERT_EQ(err, 0);
}

TEST(LlvmLibcCharacterConverterUTF8To32Test, InvalidLastByte) {
  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  // Last byte is invalid since it does not have correct starting sequence.
  // 0xC0 --> 11000000 starting sequence should be 10xxxxxx
  const char ch[4] = {static_cast<char>(0xF1), static_cast<char>(0x80),
                      static_cast<char>(0x80), static_cast<char>(0xC0)};

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[2]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[3]));
  ASSERT_EQ(err, EILSEQ);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test,
           ValidTwoByteWithExtraRead) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[3] = {static_cast<char>(0xC2), static_cast<char>(0x8E),
                      static_cast<char>(0x80)};

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_EQ(err, 0);
  // Should produce an error on 3rd byte
  err = char_conv.push(static_cast<char8_t>(ch[2]));
  ASSERT_EQ(err, EILSEQ);

  // Should produce an error since mbstate was reset
  auto wch = char_conv.pop<CharType32>();
  ASSERT_FALSE(wch.has_value());
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test, TwoValidTwoBytes) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[4] = {static_cast<char>(0xC2), static_cast<char>(0x8E),
                      static_cast<char>(0xC7), static_cast<char>(0x8C)};

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_EQ(err, 0);
  auto wch = char_conv.pop<CharType32>();
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 142);

  // Second two byte character
  err = char_conv.push(static_cast<char8_t>(ch[2]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[3]));
  ASSERT_EQ(err, 0);
  wch = char_conv.pop<CharType32>();
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 460);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test, InvalidPop) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  const char ch[2] = {static_cast<char>(0xC2), static_cast<char>(0x8E)};
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, 0);
  auto wch = char_conv.pop<CharType32>();
  ASSERT_FALSE(
      wch.has_value()); // Should fail since we have not read enough bytes
  err = char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_EQ(err, 0);
  wch = char_conv.pop<CharType32>();
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 142);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test,
           RejectOverlongTwoBytes) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[4] = {static_cast<char>(0xC1), static_cast<char>(0xBF),
                      static_cast<char>(0xC2), static_cast<char>(0x80)};

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  // Overlong encoding should be rejected on first byte U+007F
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, EILSEQ);
  ASSERT_TRUE(char_conv.isEmpty());

  // Not overlong, don't reject U+0080
  err = char_conv.push(static_cast<char8_t>(ch[2]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[3]));
  ASSERT_EQ(err, 0);
  auto wch = char_conv.pop<CharType32>();
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 128);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test,
           RejectOverlongThreeBytes) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[6] = {static_cast<char>(0xE0), static_cast<char>(0x9F),
                      static_cast<char>(0xBF), static_cast<char>(0xE0),
                      static_cast<char>(0xA0), static_cast<char>(0x80)};

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  // Overlong encoding should be rejected on second byte U+07FF
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_EQ(err, EILSEQ);
  ASSERT_TRUE(char_conv.isEmpty());

  // Not overlong, don't reject U+0800
  err = char_conv.push(static_cast<char8_t>(ch[3]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[4]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[5]));
  ASSERT_EQ(err, 0);
  auto wch = char_conv.pop<CharType32>();
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 2048);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test,
           RejectOverlongFourBytes) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[8] = {static_cast<char>(0xF0), static_cast<char>(0x8F),
                      static_cast<char>(0xBF), static_cast<char>(0xBF),
                      static_cast<char>(0xF0), static_cast<char>(0x90),
                      static_cast<char>(0x80), static_cast<char>(0x80)};

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  // Overlong encoding should be rejected on second byte U+FFFF
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_EQ(err, EILSEQ);
  ASSERT_TRUE(char_conv.isEmpty());

  // Not overlong, don't reject U+10000
  err = char_conv.push(static_cast<char8_t>(ch[4]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[5]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[6]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[7]));
  ASSERT_EQ(err, 0);
  auto wch = char_conv.pop<CharType32>();
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 65536);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test, RejectOutOfRange) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[12] = {static_cast<char>(0xF5), static_cast<char>(0x80),
                       static_cast<char>(0x80), static_cast<char>(0x80),
                       static_cast<char>(0xF4), static_cast<char>(0x90),
                       static_cast<char>(0x80), static_cast<char>(0x80),
                       static_cast<char>(0xF4), static_cast<char>(0x8F),
                       static_cast<char>(0xBF), static_cast<char>(0xBF)};

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  // Out of range code point should be rejected on first byte U+140000
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, EILSEQ);
  ASSERT_TRUE(char_conv.isEmpty());
  // Out of range code point should be rejected on second byte U+110000
  err = char_conv.push(static_cast<char8_t>(ch[4]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[5]));
  ASSERT_EQ(err, EILSEQ);
  ASSERT_TRUE(char_conv.isEmpty());

  // In range, don't reject U+10FFFF
  err = char_conv.push(static_cast<char8_t>(ch[8]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[9]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[10]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[11]));
  ASSERT_EQ(err, 0);
  auto wch = char_conv.pop<CharType32>();
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 1114111);
}

TYPED_TEST(LlvmLibcTypedCharacterConverterUTF8To32Test, RejectSurrogates) {
  using CharType32 = TypeParam;

  LIBC_NAMESPACE::internal::mbstate state;
  state.bytes_stored = 0;
  state.total_bytes = 0;
  const char ch[12] = {static_cast<char>(0xED), static_cast<char>(0xA0),
                       static_cast<char>(0x80), static_cast<char>(0xED),
                       static_cast<char>(0xBF), static_cast<char>(0xBF),
                       static_cast<char>(0xED), static_cast<char>(0x9F),
                       static_cast<char>(0xBF), static_cast<char>(0xEE),
                       static_cast<char>(0x80), static_cast<char>(0x80)};

  LIBC_NAMESPACE::internal::CharacterConverter char_conv(&state);
  // Surrogates should be rejected on second byte U+D800
  int err = char_conv.push(static_cast<char8_t>(ch[0]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[1]));
  ASSERT_EQ(err, EILSEQ);
  ASSERT_TRUE(char_conv.isEmpty());
  // Surrogates should be rejected on second byte U+DFFF
  err = char_conv.push(static_cast<char8_t>(ch[3]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[4]));
  ASSERT_EQ(err, EILSEQ);
  ASSERT_TRUE(char_conv.isEmpty());

  // Not surrogate, don't reject U+D7FF
  err = char_conv.push(static_cast<char8_t>(ch[6]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[7]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[8]));
  ASSERT_EQ(err, 0);
  auto wch = char_conv.pop<CharType32>();
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 0xd7ff);
  // Not surrogate, don't reject U+E000
  err = char_conv.push(static_cast<char8_t>(ch[9]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[10]));
  ASSERT_EQ(err, 0);
  err = char_conv.push(static_cast<char8_t>(ch[11]));
  ASSERT_EQ(err, 0);
  wch = char_conv.pop<CharType32>();
  ASSERT_TRUE(wch.has_value());
  ASSERT_EQ(static_cast<int>(wch.value()), 0xe000);
}
