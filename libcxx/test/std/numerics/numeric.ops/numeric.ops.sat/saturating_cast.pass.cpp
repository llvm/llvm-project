//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26

// <numeric>

// template<class R, class T>
//   constexpr R saturating_cast(T x) noexcept;                     // freestanding

#include <cassert>
#include <climits>
#include <concepts>
#include <limits>
#include <numeric>
#include <type_traits>

#include "test_macros.h"
#include "type_algorithms.h"

// Smaller to larger
static_assert(noexcept(std::saturating_cast<signed int>(std::numeric_limits<signed char>::max())));
static_assert(noexcept(std::saturating_cast<signed int>(std::numeric_limits<unsigned char>::max())));

static_assert(noexcept(std::saturating_cast<unsigned int>(std::numeric_limits<signed char>::max())));
static_assert(noexcept(std::saturating_cast<unsigned int>(std::numeric_limits<unsigned char>::max())));

// Same type
static_assert(noexcept(std::saturating_cast<signed long int>(std::numeric_limits<signed long int>::max())));
static_assert(noexcept(std::saturating_cast<unsigned long int>(std::numeric_limits<unsigned long int>::max())));

// Larger to smaller
static_assert(noexcept(std::saturating_cast<signed char>(std::numeric_limits<signed int>::max())));
static_assert(noexcept(std::saturating_cast<signed char>(std::numeric_limits<unsigned int>::max())));

static_assert(noexcept(std::saturating_cast<unsigned char>(std::numeric_limits<signed int>::max())));
static_assert(noexcept(std::saturating_cast<unsigned char>(std::numeric_limits<unsigned int>::max())));

// Tests

template <typename To, typename From>
constexpr bool test() {
  constexpr bool is_widening    = std::numeric_limits<To>::digits >= std::numeric_limits<From>::digits;
  constexpr bool is_to_signed   = std::is_signed_v<To>;
  constexpr bool is_from_signed = std::is_signed_v<From>;

  constexpr From from_min = std::numeric_limits<From>::min();
  constexpr From from_max = std::numeric_limits<From>::max();
  constexpr To to_min     = std::numeric_limits<To>::min();
  constexpr To to_max     = std::numeric_limits<To>::max();

  static_assert(std::is_same_v<decltype(std::saturating_cast<To>(From(0))), To>);

  assert(std::saturating_cast<To>(From(0)) == To(0));

  if constexpr (is_widening) {
    assert(std::saturating_cast<To>(from_max) == from_max);
  } else {
    assert(std::saturating_cast<To>(from_max) == to_max);
  }

  if constexpr (!is_to_signed) {
    assert(std::saturating_cast<To>(from_min) == To(0));
  }

  if constexpr (is_to_signed && is_from_signed) {
    assert(std::saturating_cast<To>(From(-1)) == To(-1));
    if constexpr (is_widening) {
      assert(std::saturating_cast<To>(from_min) == from_min);
    } else {
      assert(std::saturating_cast<To>(from_min) == to_min);
    }
  }

  return true;
}

int main(int, char**) {
  constexpr auto test_types = []<typename To, typename From> {
    static_assert(test<To, From>());
    test<To, From>();
  };

  using signed_or_unsigned = types::concatenate_t<types::signed_integer_types, types::unsigned_integer_types>;
  types::for_each_in_cartesian_product(signed_or_unsigned(), signed_or_unsigned(), test_types);

  return 0;
}
