//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for error_to_string.
///
//===----------------------------------------------------------------------===//

#include "hdr/types/size_t.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/CPP/string_view.h"
#include "src/__support/StringUtil/error_to_string.h"
#include "src/__support/StringUtil/platform_errors.h"
#include "src/__support/integer_to_string.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::get_error_string;
using LIBC_NAMESPACE::IntegerToString;
using LIBC_NAMESPACE::cpp::numeric_limits;
using LIBC_NAMESPACE::cpp::string_view;

static constexpr char MIN_INT_ERR[] = "Unknown error -2147483648";
static constexpr size_t MIN_BUFF_SIZE =
    sizeof("Unknown error ") + IntegerToString<int>::buffer_size();
static_assert(sizeof(int) != 4 || MIN_BUFF_SIZE == sizeof(MIN_INT_ERR));

TEST(LlvmLibcErrorToStringTest, KnownErrors) {
  for (auto [err_num, expected] : LIBC_NAMESPACE::PLATFORM_ERRORS) {
    EXPECT_STREQ(get_error_string(err_num), expected.data());
    EXPECT_STREQ(get_error_string(err_num, {}), expected.data());
  }
}

TEST(LlvmLibcErrorToStringTest, UnknownErrors) {
  // Format the longest string before shorter ones so NUL termination is
  // verified when overwriting non-NUL bytes in the shared thread buffer.
  if constexpr (sizeof(int) == 4) {
    EXPECT_STREQ(get_error_string(numeric_limits<int>::min()), MIN_INT_ERR);
    EXPECT_STREQ(get_error_string(numeric_limits<int>::max()),
                 "Unknown error 2147483647");
  }
  EXPECT_STREQ(get_error_string(9999), "Unknown error 9999");
  EXPECT_EQ(string_view(get_error_string(-1)), string_view("Unknown error -1"));
}

TEST(LlvmLibcErrorToStringTest, CustomBufferAtMinimumSize) {
  char buffer[MIN_BUFF_SIZE];
  for (char &c : buffer)
    c = 'x';

  const char *result = get_error_string(numeric_limits<int>::min(), buffer);
  EXPECT_EQ(result, static_cast<const char *>(buffer));
  if constexpr (sizeof(int) == 4)
    EXPECT_STREQ(result, MIN_INT_ERR);
}

TEST(LlvmLibcErrorToStringTest, CustomBufferNulTerminatesShorterError) {
  char buffer[MIN_BUFF_SIZE];
  for (char &c : buffer)
    c = 'x';

  const char *result = get_error_string(-1, buffer);
  EXPECT_EQ(result, static_cast<const char *>(buffer));
  EXPECT_STREQ(result, "Unknown error -1");
}

TEST(LlvmLibcErrorToStringTest, SmallBufferFallsBackToGenericMessage) {
  constexpr char FALLBACK[] = "Unknown error";
  EXPECT_STREQ(get_error_string(-1, {}), FALLBACK);

  char small_buffer[MIN_BUFF_SIZE - 1];
  const char *small_result =
      get_error_string(numeric_limits<int>::min(), small_buffer);
  EXPECT_STREQ(small_result, FALLBACK);
  EXPECT_NE(small_result, static_cast<const char *>(small_buffer));
}
