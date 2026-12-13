//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++17

// <optional>

// Verify that comparing deeply nested `std::optional` specializations (and
// `std::tie` / `std::tuple` over them) compiles cleanly without exponential
// constraint substitution and yields the expected results.

#include <optional>
#include <tuple>

#include "test_macros.h"

#if TEST_STD_VER >= 20
#  include <compare>
#endif

template <int N, class T = int>
struct NestedOptional {
  using type = std::optional<typename NestedOptional<N - 1, T>::type>;
};

template <class T>
struct NestedOptional<0, T> {
  using type = T;
};

using Deep = typename NestedOptional<16>::type;

constexpr bool test() {
  constexpr Deep empty{};
  constexpr Deep one{1};
  constexpr Deep two{2};

  static_assert(empty == empty);
  static_assert(one == one);
  static_assert(one != two);
  static_assert(empty < one);
  static_assert(one < two);
  static_assert(one <= two);
  static_assert(two > one);
  static_assert(two >= one);

  static_assert(empty == std::nullopt);
#if TEST_STD_VER < 20 || !defined(TEST_COMPILER_GCC)
  // GCC does not order the reversed `operator==(const optional<T>&, nullopt_t)`
  // ahead of `operator==(const T&, const optional<U>&)` for nested `optional`
  // in C++20 and later, picking the `[optional.comp.with.t]` overload instead.
  static_assert(std::nullopt == empty);
#endif
  static_assert(one != std::nullopt);
  static_assert(std::nullopt < one);
  static_assert(one > std::nullopt);

  static_assert(one == 1);
  static_assert(1 == one);
  static_assert(one < 2);
  static_assert(2 > one);

  static_assert(std::tie(one) < std::tie(two));
  static_assert(std::tie(one) == std::tie(one));

#if TEST_STD_VER >= 20
  static_assert((one <=> two) == std::strong_ordering::less);
  static_assert((one <=> 2) == std::strong_ordering::less);
  static_assert((empty <=> std::nullopt) == std::strong_ordering::equal);
#endif

  return true;
}

static_assert(test());
