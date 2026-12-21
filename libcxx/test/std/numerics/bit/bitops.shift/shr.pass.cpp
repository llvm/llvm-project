//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++29

// template <class T, class S>
//   constexpr T shr(T x, S s) noexcept;

// Constraints: Each of T and S is a signed or unsigned integer type.

#include <bit>
#include <cassert>
#include <limits>
#include <type_traits>

#include "test_macros.h"
#include "type_algorithms.h"

struct A {};
enum E1 : unsigned char { rEd };
enum class E2 : unsigned char { red };

template <class T>
concept can_shr_value = requires(T value) { std::shr(value, 1); };

static_assert(can_shr_value<int>, "Concept is broken. We should be able to shift int.");
static_assert(!can_shr_value<bool>);
static_assert(!can_shr_value<char>);
static_assert(!can_shr_value<wchar_t>);
static_assert(!can_shr_value<char8_t>);
static_assert(!can_shr_value<char16_t>);
static_assert(!can_shr_value<char32_t>);
static_assert(!can_shr_value<A>);
static_assert(!can_shr_value<A*>);
static_assert(!can_shr_value<E1>);
static_assert(!can_shr_value<E2>);

template <class T>
concept can_shr_shift = requires(T shift) { std::shr(1, shift); };

static_assert(can_shr_shift<int>, "Concept is broken. We should be able to shift by int.");
static_assert(!can_shr_shift<bool>);
static_assert(!can_shr_shift<char>);
static_assert(!can_shr_shift<wchar_t>);
static_assert(!can_shr_shift<char8_t>);
static_assert(!can_shr_shift<char16_t>);
static_assert(!can_shr_shift<char32_t>);
static_assert(!can_shr_shift<A>);
static_assert(!can_shr_shift<A*>);
static_assert(!can_shr_shift<E1>);
static_assert(!can_shr_shift<E2>);

template <class T>
constexpr bool test_signed() {
  using U             = std::make_unsigned_t<T>;
  constexpr int width = std::numeric_limits<U>::digits;
  constexpr T highbit = static_cast<T>(T(1) << (width - 1));

  ASSERT_SAME_TYPE(decltype(std::shr(T(), 0)), T);
  ASSERT_NOEXCEPT(std::shr(T(), 0));

  assert(std::shr(highbit, 0) == highbit);
  assert(std::shr(highbit, 0u) == highbit);
  assert(std::shr(highbit, 1) == (highbit >> 1));
  assert(std::shr(highbit, 1u) == (highbit >> 1));
  assert(std::shr(highbit, 2) == (highbit >> 2));
  assert(std::shr(highbit, 2u) == (highbit >> 2));
  assert(std::shr(highbit, 3) == (highbit >> 3));
  assert(std::shr(highbit, 3u) == (highbit >> 3));
  assert(std::shr(highbit, 4) == (highbit >> 4));
  assert(std::shr(highbit, 4u) == (highbit >> 4));
  assert(std::shr(highbit, 5) == (highbit >> 5));
  assert(std::shr(highbit, 5u) == (highbit >> 5));
  assert(std::shr(highbit, 6) == (highbit >> 6));
  assert(std::shr(highbit, 6u) == (highbit >> 6));
  assert(std::shr(highbit, 7) == (highbit >> 7));
  assert(std::shr(highbit, 7u) == (highbit >> 7));
  assert(std::shr(highbit, width - 1) == (highbit >> (width - 1)));
  assert(std::shr(highbit, static_cast<unsigned>(width - 1)) == (highbit >> (width - 1)));

  // Overlong right shifts sign-extend negative values and return 0 otherwise
  assert(std::shr(T(-1), width) == T(-1));
  assert(std::shr(T(-1), static_cast<unsigned>(width)) == T(-1));
  assert(std::shr(T(-1), width + 1) == T(-1));
  assert(std::shr(T(-1), static_cast<unsigned>(width + 1)) == T(-1));
  assert(std::shr(T(-1), std::numeric_limits<int>::max()) == T(-1));
  assert(std::shr(T(-1), static_cast<unsigned>(std::numeric_limits<int>::max())) == T(-1));
  assert(std::shr(T(42), width) == T(0));
  assert(std::shr(T(42), static_cast<unsigned>(width)) == T(0));
  assert(std::shr(T(42), width + 1) == T(0));
  assert(std::shr(T(42), static_cast<unsigned>(width + 1)) == T(0));

  // Negative shift amounts shift left (bidirectional)
  assert(std::shr(T(1), -1) == static_cast<T>(U(1) << 1));
  assert(std::shr(T(1), -2) == static_cast<T>(U(1) << 2));
  assert(std::shr(T(1), -3) == static_cast<T>(U(1) << 3));
  assert(std::shr(T(1), -4) == static_cast<T>(U(1) << 4));
  assert(std::shr(T(1), -5) == static_cast<T>(U(1) << 5));
  assert(std::shr(T(1), -6) == static_cast<T>(U(1) << 6));
  assert(std::shr(T(1), -7) == static_cast<T>(U(1) << 7));
  assert(std::shr(T(1), -(width - 1)) == static_cast<T>(U(1) << (width - 1)));

  // Negative overlong shifts always return 0
  assert(std::shr(T(-1), -width) == T(0));
  assert(std::shr(T(-1), -(width + 1)) == T(0));
  assert(std::shr(T(-1), std::numeric_limits<int>::min()) == T(0));

  if constexpr (width == 128) {
    assert(std::shr(highbit, 64) == (highbit >> 64));
    assert(std::shr(highbit, 64u) == (highbit >> 64));
    assert(std::shr(highbit, 127) == (highbit >> 127));
    assert(std::shr(highbit, 127u) == (highbit >> 127));
    assert(std::shr(highbit, 128) == T(-1));
    assert(std::shr(highbit, 128u) == T(-1));
    assert(std::shr(highbit, 200) == T(-1));
    assert(std::shr(highbit, 200u) == T(-1));

    assert(std::shr(T(1), -64) == static_cast<T>(U(1) << 64));
    assert(std::shr(T(1), -127) == static_cast<T>(U(1) << 127));
    assert(std::shr(T(1), -128) == T(0));
    assert(std::shr(T(1), -200) == T(0));
  } else if constexpr (width == 256) {
    assert(std::shr(highbit, 64) == (highbit >> 64));
    assert(std::shr(highbit, 64u) == (highbit >> 64));
    assert(std::shr(highbit, 127) == (highbit >> 127));
    assert(std::shr(highbit, 127u) == (highbit >> 127));
    assert(std::shr(highbit, 128) == (highbit >> 128));
    assert(std::shr(highbit, 128u) == (highbit >> 128));
    assert(std::shr(highbit, 200) == (highbit >> 200));
    assert(std::shr(highbit, 200u) == (highbit >> 200));
    assert(std::shr(highbit, 255) == T(-1));
    assert(std::shr(highbit, 255u) == T(-1));
    assert(std::shr(highbit, 256) == T(-1));
    assert(std::shr(highbit, 256u) == T(-1));

    assert(std::shr(T(1), -64) == static_cast<T>(U(1) << 64));
    assert(std::shr(T(1), -127) == static_cast<T>(U(1) << 127));
    assert(std::shr(T(1), -128) == static_cast<T>(U(1) << 128));
    assert(std::shr(T(1), -200) == static_cast<T>(U(1) << 200));
    assert(std::shr(T(1), -256) == T(0));
    assert(std::shr(T(1), -300) == T(0));
  }

#if TEST_HAS_BITINT
  // https://llvm.org/PR249427
  // Verify that std::shr behaves correctly even when S is too narrow to represent the width of T.
  if constexpr (width >= 12) {
    assert(std::shr(static_cast<T>(1729), static_cast<_BitInt(3)>(3)) == static_cast<T>(216));
    assert(std::shr(static_cast<T>(1729), static_cast<unsigned _BitInt(3)>(3)) == static_cast<T>(216));
    assert(std::shr(static_cast<T>(-1729), static_cast<_BitInt(3)>(3)) == static_cast<T>(-217));
    assert(std::shr(static_cast<T>(-1729), static_cast<unsigned _BitInt(3)>(3)) == static_cast<T>(-217));
  }
#endif

  return true;
}

template <class T>
constexpr bool test_unsigned() {
  constexpr int width = std::numeric_limits<T>::digits;
  constexpr T highbit = T(1) << (width - 1);

  ASSERT_SAME_TYPE(decltype(std::shr(T(), 0)), T);
  ASSERT_NOEXCEPT(std::shr(T(), 0));

  assert(std::shr(highbit, 0) == highbit);
  assert(std::shr(highbit, 0u) == highbit);
  assert(std::shr(highbit, 1) == (highbit >> 1));
  assert(std::shr(highbit, 1u) == (highbit >> 1));
  assert(std::shr(highbit, 2) == (highbit >> 2));
  assert(std::shr(highbit, 2u) == (highbit >> 2));
  assert(std::shr(highbit, 3) == (highbit >> 3));
  assert(std::shr(highbit, 3u) == (highbit >> 3));
  assert(std::shr(highbit, 4) == (highbit >> 4));
  assert(std::shr(highbit, 4u) == (highbit >> 4));
  assert(std::shr(highbit, 5) == (highbit >> 5));
  assert(std::shr(highbit, 5u) == (highbit >> 5));
  assert(std::shr(highbit, 6) == (highbit >> 6));
  assert(std::shr(highbit, 6u) == (highbit >> 6));
  assert(std::shr(highbit, 7) == (highbit >> 7));
  assert(std::shr(highbit, 7u) == (highbit >> 7));
  assert(std::shr(highbit, width - 1) == T(1));
  assert(std::shr(highbit, static_cast<unsigned>(width - 1)) == T(1));

  // Overlong right shifts return 0
  assert(std::shr(T(~T(0)), width) == T(0));
  assert(std::shr(T(~T(0)), static_cast<unsigned>(width)) == T(0));
  assert(std::shr(T(~T(0)), width + 1) == T(0));
  assert(std::shr(T(~T(0)), static_cast<unsigned>(width + 1)) == T(0));
  assert(std::shr(T(~T(0)), std::numeric_limits<int>::max()) == T(0));
  assert(std::shr(T(~T(0)), static_cast<unsigned>(std::numeric_limits<int>::max())) == T(0));

  // Negative shift amounts shift left (bidirectional)
  assert(std::shr(T(1), -1) == T(2));
  assert(std::shr(T(1), -2) == T(4));
  assert(std::shr(T(1), -3) == T(8));
  assert(std::shr(T(1), -4) == T(16));
  assert(std::shr(T(1), -5) == T(32));
  assert(std::shr(T(1), -6) == T(64));
  assert(std::shr(T(1), -7) == T(128));
  assert(std::shr(T(1), -(width - 1)) == (T(1) << (width - 1)));

  // Negative overlong shifts always return 0
  assert(std::shr(T(~T(0)), -width) == T(0));
  assert(std::shr(T(~T(0)), -(width + 1)) == T(0));
  assert(std::shr(T(1), std::numeric_limits<int>::min()) == T(0));

  if constexpr (width == 128) {
    assert(std::shr(highbit, 64) == (highbit >> 64));
    assert(std::shr(highbit, 64u) == (highbit >> 64));
    assert(std::shr(highbit, 127) == T(1));
    assert(std::shr(highbit, 127u) == T(1));
    assert(std::shr(highbit, 128) == T(0));
    assert(std::shr(highbit, 128u) == T(0));
    assert(std::shr(highbit, 200) == T(0));
    assert(std::shr(highbit, 200u) == T(0));

    assert(std::shr(T(1), -64) == T(1) << 64);
    assert(std::shr(T(1), -127) == T(1) << 127);
    assert(std::shr(T(1), -128) == T(0));
    assert(std::shr(T(1), -200) == T(0));
  } else if constexpr (width == 256) {
    assert(std::shr(highbit, 64) == (highbit >> 64));
    assert(std::shr(highbit, 64u) == (highbit >> 64));
    assert(std::shr(highbit, 127) == (highbit >> 127));
    assert(std::shr(highbit, 127u) == (highbit >> 127));
    assert(std::shr(highbit, 128) == (highbit >> 128));
    assert(std::shr(highbit, 128u) == (highbit >> 128));
    assert(std::shr(highbit, 200) == (highbit >> 200));
    assert(std::shr(highbit, 200u) == (highbit >> 200));
    assert(std::shr(highbit, 255) == T(1));
    assert(std::shr(highbit, 255u) == T(1));
    assert(std::shr(highbit, 256) == T(0));
    assert(std::shr(highbit, 256u) == T(0));
    assert(std::shr(highbit, 300) == T(0));
    assert(std::shr(highbit, 300u) == T(0));

    assert(std::shr(T(1), -64) == T(1) << 64);
    assert(std::shr(T(1), -127) == T(1) << 127);
    assert(std::shr(T(1), -128) == T(1) << 128);
    assert(std::shr(T(1), -200) == T(1) << 200);
    assert(std::shr(T(1), -255) == T(1) << 255);
    assert(std::shr(T(1), -256) == T(0));
    assert(std::shr(T(1), -300) == T(0));
  }

#if TEST_HAS_BITINT
  // https://llvm.org/PR249427
  // Verify that std::shr behaves correctly even when S is too narrow to represent the width of T.
  if constexpr (width >= 12) {
    assert(std::shr(static_cast<T>(1729u), static_cast<_BitInt(3)>(3)) == static_cast<T>(216u));
    assert(std::shr(static_cast<T>(1729u), static_cast<unsigned _BitInt(3)>(3)) == static_cast<T>(216u));
  }
#endif

  return true;
}

int main(int, char**) {
  constexpr auto test_type = []<class T> {
    if constexpr (std::is_signed_v<T>) {
      static_assert(test_signed<T>());
      test_signed<T>();
    } else {
      static_assert(test_unsigned<T>());
      test_unsigned<T>();
    }
  };

  types::for_each(types::unsigned_integer_types{}, test_type);
  types::for_each(types::signed_integer_types{}, test_type);

#if TEST_HAS_BITINT
  using bitint_types = types::type_list<
      signed _BitInt(32),
      unsigned _BitInt(32),
      signed _BitInt(64),
      unsigned _BitInt(64)
#  if __BITINT_MAXWIDTH__ >= 128
          ,
      signed _BitInt(128),
      unsigned _BitInt(128)
#  endif
#  if __BITINT_MAXWIDTH__ >= 256
          ,
      signed _BitInt(256),
      unsigned _BitInt(256)
#  endif
      >;
  types::for_each(bitint_types{}, test_type);
#endif

  return 0;
}
