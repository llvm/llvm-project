//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++29

// template<class T>
//   constexpr T bit_reverse(T x) noexcept;

// Constraints: T is an unsigned integer type ([basic.fundamental]).

#include <bit>
#include <cassert>
#include <cstdint>

#include "test_macros.h"
#include "type_algorithms.h"

struct A {};
enum E1 : unsigned char {};
enum class E2 : unsigned char {};

template <class T>
concept can_reverse = requires(T x) { std::bit_reverse(x); };

static_assert(!can_reverse<bool>);
static_assert(!can_reverse<char>);
static_assert(!can_reverse<wchar_t>);
static_assert(!can_reverse<char8_t>);
static_assert(!can_reverse<char16_t>);
static_assert(!can_reverse<char32_t>);
static_assert(!can_reverse<int>);
static_assert(!can_reverse<float>);
static_assert(!can_reverse<A>);
static_assert(!can_reverse<A*>);
static_assert(!can_reverse<E1>);
static_assert(!can_reverse<E2>);

template <class T>
constexpr bool test() {
  constexpr int width = std::numeric_limits<T>::digits;

  assert(std::bit_reverse(T(0)) == T(0));
  assert(std::bit_reverse(T(-1)) == T(-1));

  constexpr T greatest_bit = T(1) << (width - 1);
  assert(std::bit_reverse(T(1)) == greatest_bit);
  assert(std::bit_reverse(greatest_bit) == T(1));

  if constexpr (width == 8) {
    assert(std::bit_reverse(T{0xAA}) == T{0x55});
    assert(std::bit_reverse(T{0x55}) == T{0xAA});
    assert(std::bit_reverse(T{0x88}) == T{0x11});
    assert(std::bit_reverse(T{0x11}) == T{0x88});
  } else if constexpr (width == 16) {
    assert(std::bit_reverse(T{0xAAAA}) == T{0x5555});
    assert(std::bit_reverse(T{0x5555}) == T{0xAAAA});
    assert(std::bit_reverse(T{0x8888}) == T{0x1111});
    assert(std::bit_reverse(T{0x1111}) == T{0x8888});
  } else if constexpr (width == 32) {
    assert(std::bit_reverse(T{0xAAAAAAAA}) == T{0x55555555});
    assert(std::bit_reverse(T{0x55555555}) == T{0xAAAAAAAA});
    assert(std::bit_reverse(T{0x88888888}) == T{0x11111111});
    assert(std::bit_reverse(T{0x11111111}) == T{0x88888888});
  } else if constexpr (width == 64) {
    assert(std::bit_reverse(T{0xAAAAAAAAAAAAAAAA}) == T{0x5555555555555555});
    assert(std::bit_reverse(T{0x5555555555555555}) == T{0xAAAAAAAAAAAAAAAA});
    assert(std::bit_reverse(T{0x8888888888888888}) == T{0x1111111111111111});
    assert(std::bit_reverse(T{0x1111111111111111}) == T{0x8888888888888888});
  } else if constexpr (width == 128) {
    constexpr T value    = (T(0xAAAAAAAAAAAAAAAA) << 64) | T(0x1111111111111111);
    constexpr T expected = (T(0x8888888888888888) << 64) | T(0x5555555555555555);
    assert(std::bit_reverse(value) == expected);
    constexpr T reverse_value    = (T(0x1111111111111111) << 64) | T(0xAAAAAAAAAAAAAAAA);
    constexpr T reverse_expected = (T(0x5555555555555555) << 64) | T(0x8888888888888888);
    assert(std::bit_reverse(reverse_value) == reverse_expected);
    assert(std::bit_reverse(T(1) << 64) == (T(1) << 63));
    assert(std::bit_reverse(T(1) << 63) == (T(1) << 64));
  }

  return true;
}

int main(int, char**) {
  constexpr auto test_type = []<class T> {
    static_assert(test<T>());
    test<T>();
  };

  types::for_each(types::unsigned_integer_types(), test_type);
  // TODO(https://github.com/llvm/llvm-project/p/247600): Remove extra list
  // for _BitInt types once types::unsigned_integer_types includes them.
#if TEST_HAS_BITINT
  types::for_each(types::bit_uints_8_16_32_64(), test_type);
#endif

  return 0;
}
