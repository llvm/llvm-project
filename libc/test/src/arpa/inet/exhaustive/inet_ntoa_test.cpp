//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Exhaustive test for inet_ntoa over all 2^32 IPv4 addresses.
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "hdr/types/struct_in_addr.h"
#include "src/__support/ctype_utils.h"
#include "src/__support/net/byte_order.h"
#include "src/arpa/inet/inet_ntoa.h"
#include "test/UnitTest/Test.h"
#include "test/src/arpa/inet/exhaustive/exhaustive_test.h"

#include <cstddef>

// Longest result is "255.255.255.255" plus the terminating null byte.
static constexpr size_t MAX_RESULT_SIZE = 16;

// `value` holds the octets from most to least significant, so that consecutive
// values share their leading octets.
static struct in_addr make_addr(uint32_t value) {
  struct in_addr addr;
  addr.s_addr = LIBC_NAMESPACE::net::hton(value);
  return addr;
}

// Reference formatting which shares only the digit to character conversion
// with the implementation. `dst` must have room for MAX_RESULT_SIZE bytes.
static void format_expected(uint32_t value, char *dst) {
  for (int shift = 24; shift >= 0; shift -= 8) {
    int octet = static_cast<int>((value >> shift) & 0xff);
    if (octet >= 100)
      *dst++ = LIBC_NAMESPACE::internal::int_to_b36_char(octet / 100);
    if (octet >= 10)
      *dst++ = LIBC_NAMESPACE::internal::int_to_b36_char(octet / 10 % 10);
    *dst++ = LIBC_NAMESPACE::internal::int_to_b36_char(octet % 10);
    *dst++ = shift == 0 ? '\0' : '.';
  }
}

// Never reads `actual` past the first byte that differs from `expected`, so a
// result with a missing null terminator is reported instead of overread.
static bool matches_expected(const char *expected, const char *actual) {
  for (size_t i = 0; i < MAX_RESULT_SIZE; ++i) {
    if (actual[i] != expected[i])
      return false;
    if (expected[i] == '\0')
      return true;
  }
  return false;
}

static bool check(uint32_t value) {
  char expected[MAX_RESULT_SIZE];
  format_expected(value, expected);
  const char *actual = LIBC_NAMESPACE::inet_ntoa(make_addr(value));
  return actual != nullptr && matches_expected(expected, actual);
}

TEST(LlvmLibcInetNtoaExhaustiveTest, AllAddresses) {
  ExhaustiveResult result = check_all_uint32(check);

  // Repeat the lowest failing address on this thread to report its strings.
  if (result.failed > 0) {
    char expected[MAX_RESULT_SIZE];
    format_expected(result.first_failure, expected);
    EXPECT_STREQ(expected,
                 LIBC_NAMESPACE::inet_ntoa(make_addr(result.first_failure)));
  }
  ASSERT_EQ(result.failed, uint64_t{0});
}
