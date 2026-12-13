//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++29

// template<class T>
//   constexpr T bit_expand(T x, T m) noexcept;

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
concept can_expand = requires(T x) { std::bit_expand(x, x); };

static_assert(!can_expand<bool>);
static_assert(!can_expand<char>);
static_assert(!can_expand<wchar_t>);
static_assert(!can_expand<char8_t>);
static_assert(!can_expand<char16_t>);
static_assert(!can_expand<char32_t>);
static_assert(!can_expand<int>);
static_assert(!can_expand<float>);
static_assert(!can_expand<A>);
static_assert(!can_expand<A*>);
static_assert(!can_expand<E1>);
static_assert(!can_expand<E2>);

template <class T>
constexpr bool test() {
  constexpr int width = std::numeric_limits<T>::digits;

  assert(std::bit_expand(T(0), T(0)) == T(0));
  assert(std::bit_expand(T(-1), T(0)) == T(0));
  assert(std::bit_expand(T(0), T(-1)) == T(0));
  assert(std::bit_expand(T(-1), T(-1)) == T(-1));

  if constexpr (width >= 8) {
    assert(std::bit_expand(T(0x0F), T(0xFF)) == T(0x0F));
    assert(std::bit_expand(T(0x0F), T(0xF0)) == T(0xF0));
    assert(std::bit_expand(T(0x0A), T(0xCC)) == T(0x88));
    assert(std::bit_expand(T(0x0F), T(0xAA)) == T(0xAA));
  }
  if constexpr (width >= 16) {
    assert(std::bit_expand(T(0xA5), T(0xAAAA)) == T(0x8822));
    assert(std::bit_expand(T(0x01), T(0xAAAA)) == T(0x0002));
    assert(std::bit_expand(T(0x02), T(0xAAAA)) == T(0x0008));
    assert(std::bit_expand(T(0x80), T(0xAAAA)) == T(0x8000));
  }
  if constexpr (width >= 32) {
    assert(std::bit_expand(T(0xAAAA), T(0xAAAAAAAA)) == T(0x88888888));
    assert(std::bit_expand(T(0x0001), T(0xAAAAAAAA)) == T(0x00000002));
    assert(std::bit_expand(T(0x0002), T(0xAAAAAAAA)) == T(0x00000008));
    assert(std::bit_expand(T(0x8000), T(0xAAAAAAAA)) == T(0x80000000));
  }
  if constexpr (width >= 64) {
    assert(std::bit_expand(T(0xAAAAAAAA), T(0xAAAAAAAAAAAAAAAA)) == T(0x8888888888888888));
    assert(std::bit_expand(T(0x00000001), T(0xAAAAAAAAAAAAAAAA)) == T(0x0000000000000002));
    assert(std::bit_expand(T(0x00000002), T(0xAAAAAAAAAAAAAAAA)) == T(0x0000000000000008));
    assert(std::bit_expand(T(0x80000000), T(0xAAAAAAAAAAAAAAAA)) == T(0x8000000000000000));
  }
  if constexpr (width >= 128) {
    constexpr T mask     = (T(0xAAAAAAAAAAAAAAAA) << 64) | T(0xAAAAAAAAAAAAAAAA);
    constexpr T expected = (T(0x8888888888888888) << 64) | T(0x8888888888888888);
    assert(std::bit_expand(T(0xAAAAAAAAAAAAAAAA), mask) == expected);
    assert(std::bit_expand(T(0x01), mask) == T(0x02));
    assert(std::bit_expand(T(0x02), mask) == T(0x08));
    assert(std::bit_expand(T(0x8000000000000000), mask) == (T(1) << 127));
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
