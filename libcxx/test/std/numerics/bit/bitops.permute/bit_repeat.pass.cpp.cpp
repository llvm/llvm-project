//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++29

// template<class T>
//   constexpr T bit_repeat(T x, int l);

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
concept can_repeat = requires(T x) { std::bit_repeat(x, 0); };

static_assert(!can_repeat<bool>);
static_assert(!can_repeat<char>);
static_assert(!can_repeat<wchar_t>);
static_assert(!can_repeat<char8_t>);
static_assert(!can_repeat<char16_t>);
static_assert(!can_repeat<char32_t>);
static_assert(!can_repeat<int>);
static_assert(!can_repeat<float>);
static_assert(!can_repeat<A>);
static_assert(!can_repeat<A*>);
static_assert(!can_repeat<E1>);
static_assert(!can_repeat<E2>);

template <class T>
constexpr bool test() {
  constexpr int width = std::numeric_limits<T>::digits;

  assert(std::bit_repeat(T(0), 1) == T(0));
  assert(std::bit_repeat(T(0), 2) == T(0));
  assert(std::bit_repeat(T(0), 3) == T(0));
  assert(std::bit_repeat(T(0), 4) == T(0));
  assert(std::bit_repeat(T(0), std::numeric_limits<int>::max()) == T(0));

  assert(std::bit_repeat(T(1), 1) == T(-1));
  assert(std::bit_repeat(T(-1), 1) == T(-1));
  assert(std::bit_repeat(T(-1), 2) == T(-1));
  assert(std::bit_repeat(T(-1), 3) == T(-1));
  assert(std::bit_repeat(T(-1), 4) == T(-1));
  assert(std::bit_repeat(T(-1), std::numeric_limits<int>::max()) == T(-1));

  if constexpr (width >= 8) {
    assert((std::bit_repeat(T(0x0A), 4) & T(0xFF)) == T(0xAA));
    assert((std::bit_repeat(T(0x05), 3) & T(0xFF)) == T(0x6D));
    assert((std::bit_repeat(T(0x0C), 3) & T(0xFF)) == T(0x24));
    assert(std::bit_repeat(T(0xA5), width) == T(0xA5));
    assert(std::bit_repeat(T(0xA5), width + 1) == T(0xA5));
  }
  if constexpr (width >= 16) {
    assert((std::bit_repeat(T(0x0A), 4) & T(0xFFFF)) == T(0xAAAA));
    assert((std::bit_repeat(T(0x05), 4) & T(0xFFFF)) == T(0x5555));
    assert((std::bit_repeat(T(0x0C), 4) & T(0xFFFF)) == T(0xCCCC));
    assert((std::bit_repeat(T(0x03), 4) & T(0xFFFF)) == T(0x3333));
  }
  if constexpr (width >= 32) {
    assert((std::bit_repeat(T(0x0A), 4) & T(0xFFFFFFFF)) == T(0xAAAAAAAA));
    assert((std::bit_repeat(T(0x05), 4) & T(0xFFFFFFFF)) == T(0x55555555));
    assert((std::bit_repeat(T(0x0C), 4) & T(0xFFFFFFFF)) == T(0xCCCCCCCC));
    assert((std::bit_repeat(T(0x03), 4) & T(0xFFFFFFFF)) == T(0x33333333));
  }
  if constexpr (width >= 64) {
    assert((std::bit_repeat(T(0x0A), 4) & T(0xFFFFFFFFFFFFFFFF)) == T(0xAAAAAAAAAAAAAAAA));
    assert((std::bit_repeat(T(0x05), 4) & T(0xFFFFFFFFFFFFFFFF)) == T(0x5555555555555555));
    assert((std::bit_repeat(T(0x0C), 4) & T(0xFFFFFFFFFFFFFFFF)) == T(0xCCCCCCCCCCCCCCCC));
    assert((std::bit_repeat(T(0x03), 4) & T(0xFFFFFFFFFFFFFFFF)) == T(0x3333333333333333));
  }
  if constexpr (width >= 128) {
    constexpr T repeated_a = (T(0xAAAAAAAAAAAAAAAA) << 64) | T(0xAAAAAAAAAAAAAAAA);
    constexpr T repeated_5 = (T(0x5555555555555555) << 64) | T(0x5555555555555555);
    constexpr T repeated_c = (T(0xCCCCCCCCCCCCCCCC) << 64) | T(0xCCCCCCCCCCCCCCCC);
    constexpr T repeated_3 = (T(0x3333333333333333) << 64) | T(0x3333333333333333);
    assert(std::bit_repeat(T(0x0A), 4) == repeated_a);
    assert(std::bit_repeat(T(0x05), 4) == repeated_5);
    assert(std::bit_repeat(T(0x0C), 4) == repeated_c);
    assert(std::bit_repeat(T(0x03), 4) == repeated_3);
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
