//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++29

// template<class T>
// class wide_result {
// public:
//   constexpr wide_result(T high, T low) noexcept
//     : high-bits(high), low-bits(low) {}
//
//   constexpr T high() const noexcept { return high-bits; }
//   constexpr T low() const noexcept { return low-bits; }
//
//   friend constexpr bool operator==(const wide_result&, const wide_result&) = default;
//   friend constexpr strong_ordering operator<=>(const wide_result& x, const wide_result& y)
//     = default;
// private:
//   T high-bits, low-bits; // exposition only
// };

#include <cassert>
#include <compare>
#include <concepts>
#include <limits>
#include <numeric>
#include <type_traits>

#include "test_macros.h"
#include "type_algorithms.h"

template <class T>
constexpr bool test() {
  using WT = std::wide_result<T>;

  static_assert(std::equality_comparable<WT>);
  static_assert(std::totally_ordered<WT>);
  static_assert(std::three_way_comparable<WT>);
  static_assert(std::is_trivially_copyable_v<WT>);
  static_assert(std::is_trivially_destructible_v<WT>);
  static_assert(std::is_standard_layout_v<WT>);

  constexpr WT zero{T(0), T(0)};
  constexpr WT one_high{T(1), T(0)};
  constexpr WT one_low{T(0), T(1)};
  constexpr WT all_ones{T(~T(0)), T(~T(0))};

  static_assert(std::is_same_v<decltype(zero.high()), T>);
  static_assert(std::is_same_v<decltype(zero.low()), T>);
  static_assert(std::is_same_v<decltype(zero <=> zero), std::strong_ordering>);
  static_assert(noexcept(WT(T(0), T(0))));
  static_assert(noexcept(zero.high()));
  static_assert(noexcept(zero.low()));
  static_assert(noexcept(zero <=> zero));

  assert(zero.high() == T(0));
  assert(zero.low() == T(0));
  assert(one_high.high() == T(1));
  assert(one_high.low() == T(0));
  assert(one_low.high() == T(0));
  assert(one_low.low() == T(1));

  assert(zero == zero);
  assert(zero != one_high);
  assert(zero < one_high);
  assert(zero <= one_high);
  assert(one_high > zero);
  assert(one_high >= zero);
  assert(one_high < all_ones);
  assert(all_ones > one_high);

  return true;
}

int main(int, char**) {
#if TEST_HAS_BITINT
  using test_types =
      types::concatenate_t< types::unsigned_integer_types,
                            types::type_list<unsigned _BitInt(32),
                                             unsigned _BitInt(64)
#  if __BITINT_MAXWIDTH__ >= 128
                                                 ,
                                             unsigned _BitInt(128)
#  endif
#  if __BITINT_MAXWIDTH__ >= 256
                                                 ,
                                             unsigned _BitInt(256)
#  endif
                                             > >;
#else
  using test_types = types::unsigned_integer_types;
#endif

  types::for_each(test_types{}, []<class T> {
    static_assert(test<T>());
    test<T>();
  });

  return 0;
}
