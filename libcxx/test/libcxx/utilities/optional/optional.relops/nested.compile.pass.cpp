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
// GCC does not implement CWG2445 (partial ordering of reversed candidates),
// so in C++20 and later `std::nullopt == empty` picks `[optional.comp.with.t]`
// instead of the reversed `[optional.nullops]` overload and evaluates to
// `false` (still reproduces on GCC 16).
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
static_assert(std::tie(one, two) < std::tie(two, one));
static_assert(std::tie(one, two) == std::tie(one, two));

constexpr std::tuple<Deep, Deep> tup1{one, two};
constexpr std::tuple<Deep, Deep> tup2{two, one};
static_assert(tup1 < tup2);
static_assert(tup1 == tup1);

constexpr std::optional<std::tuple<Deep, Deep>> opt_tup1{tup1};
constexpr std::optional<std::tuple<Deep, Deep>> opt_tup2{tup2};
static_assert(opt_tup1 < opt_tup2);
static_assert(opt_tup1 == opt_tup1);

#if TEST_STD_VER >= 20
static_assert((one <=> two) == std::strong_ordering::less);
static_assert((one <=> 2) == std::strong_ordering::less);
static_assert((empty <=> std::nullopt) == std::strong_ordering::equal);
#endif
