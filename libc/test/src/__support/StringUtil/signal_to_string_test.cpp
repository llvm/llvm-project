//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for get_signal_string.
///
//===----------------------------------------------------------------------===//

#include "hdr/signal_macros.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/StringUtil/signal_to_string.h"
#include "src/__support/integer_to_string.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::get_signal_string;

TEST(LlvmLibcSignalToStringTest, BuildsTerminatedString) {
  char buffer[64];
  for (char &c : buffer)
    c = 'x';
  EXPECT_STREQ(get_signal_string(12345, buffer), "Unknown signal 12345");

  for (char &c : buffer)
    c = 'x';
  EXPECT_STREQ(get_signal_string(SIGRTMIN + 1, buffer), "Real-time signal 1");
}

TEST(LlvmLibcSignalToStringTest, SmallBufferGivesBaseString) {
  char buffer[4];
  EXPECT_STREQ(get_signal_string(12345, buffer), "Unknown signal");
}

TEST(LlvmLibcSignalToStringTest, NoRoomForTerminatorGivesBaseString) {
  // Room for the longest text but not for a terminator after it.
  constexpr size_t SIZE = sizeof("Unknown signal") +
                          LIBC_NAMESPACE::IntegerToString<int>::buffer_size();
  char buffer[SIZE + 1];
  buffer[SIZE] = 'x';

  EXPECT_STREQ(
      get_signal_string(LIBC_NAMESPACE::cpp::numeric_limits<int>::min(),
                        {buffer, SIZE}),
      "Unknown signal");
  EXPECT_EQ(buffer[SIZE], 'x');
}
