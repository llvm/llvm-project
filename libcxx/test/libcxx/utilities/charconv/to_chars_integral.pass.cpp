//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <__charconv/to_chars_integral.h>
#include <cassert>
#include <cstddef>
#include <cstring>

#include "test_macros.h"

static void check(std::__to_chars_result result, const char* first, const char* expected) {
#if TEST_STD_VER >= 11
  assert(result.__ec == std::errc{});
#else
  assert(result.__ec == std::errc(0));
#endif
  const std::size_t size = std::strlen(expected);
  assert(static_cast<std::size_t>(result.__ptr - first) == size);
  assert(std::memcmp(first, expected, size) == 0);
}

int main(int, char**) {
  char buffer[200];

  unsigned long long native = 18446744073709551615ULL;
  check(std::__to_chars_integral(buffer, buffer + sizeof(buffer), native, 10), buffer, "18446744073709551615");

#if TEST_HAS_BITINT && __BITINT_MAXWIDTH__ >= 256
  unsigned _BitInt(256) wide = (static_cast<unsigned _BitInt(256)>(1) << 200) | 12345;
  check(std::__to_chars_integral(buffer, buffer + sizeof(buffer), wide, 10),
        buffer,
        "1606938044258990275541962092341162602522202993782792835313721");

  signed _BitInt(256) negative = -((static_cast<signed _BitInt(256)>(1) << 200) + 9);
  check(std::__to_chars_integral(buffer, buffer + sizeof(buffer), negative, 10),
        buffer,
        "-1606938044258990275541962092341162602522202993782792835301385");

  char storage[] = {'x', 'x', 'a', 'b', 'c', 'y', 'y'};

  std::__to_chars_result short_result = std::__to_chars_integral(storage + 2, storage + 5, wide, 10);
  assert(short_result.__ec == std::errc::value_too_large);
  assert(short_result.__ptr == storage + 5);
  assert(storage[0] == 'x' && storage[1] == 'x' && storage[5] == 'y' && storage[6] == 'y');
#endif

  return 0;
}
