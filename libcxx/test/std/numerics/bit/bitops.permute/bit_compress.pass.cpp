//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++29

// template<class T>
//   constexpr T bit_compress(T x, T m) noexcept;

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
concept can_compress = requires(T x) { std::bit_compress(x, x); };

static_assert(!can_compress<bool>);
static_assert(!can_compress<char>);
static_assert(!can_compress<wchar_t>);
static_assert(!can_compress<char8_t>);
static_assert(!can_compress<char16_t>);
static_assert(!can_compress<char32_t>);
static_assert(!can_compress<int>);
static_assert(!can_compress<float>);
static_assert(!can_compress<A>);
static_assert(!can_compress<A*>);
static_assert(!can_compress<E1>);
static_assert(!can_compress<E2>);

template <class T>
constexpr bool test() {
  constexpr int width = std::numeric_limits<T>::digits;

  assert(std::bit_compress(T(0), T(0)) == T(0));
  assert(std::bit_compress(T(-1), T(0)) == T(0));
  assert(std::bit_compress(T(0), T(-1)) == T(0));
  assert(std::bit_compress(T(-1), T(-1)) == T(-1));

  if constexpr (width >= 8) {
    assert(std::bit_compress(T(0xFF), T(0x0F)) == T(0x0F));
    assert(std::bit_compress(T(0xFF), T(0xF0)) == T(0x0F));
    assert(std::bit_compress(T(0xAA), T(0xCC)) == T(0x0A));
    assert(std::bit_compress(T(0xFF), T(0xAA)) == T(0x0F));
  }
  if constexpr (width >= 16) {
    constexpr T mask = T(0xAAAA);
    assert(std::bit_compress(T(-1), mask) == T(0xFF));
    assert(std::bit_compress(T(0x0002), mask) == T(0x01));
    assert(std::bit_compress(T(0x0008), mask) == T(0x02));
    assert(std::bit_compress(T(0x8000), mask) == T(0x80));
  }
  if constexpr (width >= 32) {
    constexpr T mask = T(0xAAAAAAAA);
    assert(std::bit_compress(T(-1), mask) == T(0xFFFF));
    assert(std::bit_compress(T(0x00000002), mask) == T(0x01));
    assert(std::bit_compress(T(0x00000008), mask) == T(0x02));
    assert(std::bit_compress(T(0x80000000), mask) == T(0x8000));
  }
  if constexpr (width >= 64) {
    constexpr T mask = T(0xAAAAAAAAAAAAAAAA);
    assert(std::bit_compress(T(-1), mask) == T(0xFFFFFFFF));
    assert(std::bit_compress(T(0x0000000000000002), mask) == T(0x01));
    assert(std::bit_compress(T(0x0000000000000008), mask) == T(0x02));
    assert(std::bit_compress(T(0x8000000000000000), mask) == T(0x80000000));
  }
  if constexpr (width >= 128) {
    constexpr T mask = (T(0xAAAAAAAAAAAAAAAA) << 64) | T(0xAAAAAAAAAAAAAAAA);
    assert(std::bit_compress(T(-1), mask) == T(0xFFFFFFFFFFFFFFFF));
    assert(std::bit_compress(T(1) << 1, mask) == T(0x01));
    assert(std::bit_compress(T(1) << 3, mask) == T(0x02));
    assert(std::bit_compress(T(1) << 127, mask) == T(0x8000000000000000));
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
