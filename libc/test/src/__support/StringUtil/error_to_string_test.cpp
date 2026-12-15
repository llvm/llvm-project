//===-- Unittests for error_to_string -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/limits.h"
#include "src/__support/StringUtil/error_to_string.h"
#include "src/__support/StringUtil/platform_errors.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::get_error_string;
using LIBC_NAMESPACE::cpp::numeric_limits;

namespace {

static_assert(sizeof(int) == 4);
constexpr char MIN_INT_ERR[] = "Unknown error -2147483648";

} // namespace

TEST(LlvmLibcErrorToStringTest, KnownErrors) {
  for (auto [err_num, expected] : LIBC_NAMESPACE::PLATFORM_ERRORS)
    EXPECT_STREQ(get_error_string(err_num), expected.data());
}

TEST(LlvmLibcErrorToStringTest, UnknownErrors) {
  // Format the longest string before shorter ones so NUL termination is
  // verified when overwriting non-NUL bytes in the shared thread buffer.
  EXPECT_STREQ(get_error_string(numeric_limits<int>::min()), MIN_INT_ERR);
  EXPECT_STREQ(get_error_string(numeric_limits<int>::max()),
               "Unknown error 2147483647");
  EXPECT_STREQ(get_error_string(9999), "Unknown error 9999");
  EXPECT_STREQ(get_error_string(-1), "Unknown error -1");
}

TEST(LlvmLibcErrorToStringTest, CustomBufferAtMinimumSize) {
  char buffer[sizeof(MIN_INT_ERR)];
  for (char &c : buffer)
    c = 'x';

  const char *result = get_error_string(numeric_limits<int>::min(), buffer);
  EXPECT_EQ(result, static_cast<const char *>(buffer));
  EXPECT_STREQ(result, MIN_INT_ERR);
}

TEST(LlvmLibcErrorToStringTest, SmallBufferFallsBackToGenericMessage) {
  constexpr char FALLBACK[] = "Unknown error";
  EXPECT_STREQ(get_error_string(-1, {}), FALLBACK);

  char small_buffer[sizeof(MIN_INT_ERR) - 1];
  const char *small_result =
      get_error_string(numeric_limits<int>::min(), small_buffer);
  EXPECT_STREQ(small_result, FALLBACK);
  EXPECT_NE(small_result, static_cast<const char *>(small_buffer));
}
