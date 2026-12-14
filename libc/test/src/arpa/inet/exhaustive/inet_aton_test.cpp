//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Exhaustive test for inet_aton over all 2^32 IPv4 addresses, written in each
/// of the a.b.c.d, a.b.c, a.b and a notations.
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "hdr/types/struct_in_addr.h"
#include "src/__support/ctype_utils.h"
#include "src/__support/net/byte_order.h"
#include "src/arpa/inet/inet_aton.h"
#include "test/UnitTest/Test.h"
#include "test/src/arpa/inet/exhaustive/exhaustive_test.h"

#include <cstddef>
#include <iostream>

// Longest input is "0xff.0xff.0xff.0xff" plus the terminating null byte.
static constexpr size_t MAX_INPUT_SIZE = 20;

// Writes `part` in `base` with the prefix which selects that base, and returns
// the position after the last character written.
static char *format_part(uint32_t part, uint32_t base, char *dst) {
  // The largest part has 11 octal digits.
  char digits[11];
  size_t num_digits = 0;
  do {
    digits[num_digits++] = LIBC_NAMESPACE::internal::int_to_b36_char(
        static_cast<int>(part % base));
    part /= base;
  } while (part != 0);

  if (base == 8 || base == 16)
    *dst++ = '0';
  if (base == 16)
    *dst++ = 'x';
  while (num_digits > 0)
    *dst++ = digits[--num_digits];
  return dst;
}

// `value` holds the octets from most to least significant. All parts but the
// last hold one octet each, and the last part holds all the remaining octets.
// `dst` must have room for MAX_INPUT_SIZE bytes.
static void format_input(uint32_t value, int num_parts, uint32_t base,
                         char *dst) {
  for (int i = 0; i < num_parts - 1; ++i) {
    dst = format_part((value >> (24 - 8 * i)) & 0xff, base, dst);
    *dst++ = '.';
  }
  dst = format_part(value & (0xffffffffU >> (8 * (num_parts - 1))), base, dst);
  *dst = '\0';
}

static bool check(uint32_t value, int num_parts, uint32_t base) {
  char input[MAX_INPUT_SIZE];
  format_input(value, num_parts, base, input);
  uint32_t expected = LIBC_NAMESPACE::net::hton(value);
  struct in_addr addr;
  // Start from a wrong address to detect a call which does not write to it.
  addr.s_addr = ~expected;
  return LIBC_NAMESPACE::inet_aton(input, &addr) == 1 &&
         addr.s_addr == expected;
}

class LlvmLibcInetAtonExhaustiveTest : public LIBC_NAMESPACE::testing::Test {
public:
  void test_all_notations(uint32_t base) {
    for (int num_parts = 4; num_parts >= 1; --num_parts) {
      std::cout << "-- Testing " << num_parts << " part addresses in base "
                << base << " --" << std::endl;
      ExhaustiveResult result = check_all_uint32(
          [=](uint32_t value) { return check(value, num_parts, base); });

      // Repeat the lowest failing address on this thread to report it.
      if (result.failed > 0) {
        char input[MAX_INPUT_SIZE];
        format_input(result.first_failure, num_parts, base, input);
        std::cout << "First failing input: " << input << std::endl;
        uint32_t expected = LIBC_NAMESPACE::net::hton(result.first_failure);
        struct in_addr addr;
        addr.s_addr = ~expected;
        EXPECT_EQ(LIBC_NAMESPACE::inet_aton(input, &addr), 1);
        EXPECT_EQ(addr.s_addr, expected);
      }
      ASSERT_EQ(result.failed, uint64_t{0});
    }
  }
};

TEST_F(LlvmLibcInetAtonExhaustiveTest, Decimal) { test_all_notations(10); }

TEST_F(LlvmLibcInetAtonExhaustiveTest, Octal) { test_all_notations(8); }

TEST_F(LlvmLibcInetAtonExhaustiveTest, Hexadecimal) { test_all_notations(16); }
