//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14, c++17

// <utility>

//   constexpr bool cmp_greater_equal(T t, U u) noexcept; // C++20

#include <utility>
#include <cassert>
#include <limits>
#include <numeric>
#include <tuple>
#include <type_traits>

#include "test_macros.h"
#include "type_algorithms.h"

template <typename T>
struct Tuple {
  T min;
  T max;
  T mid;
  constexpr Tuple() {
    min = std::numeric_limits<T>::min();
    max = std::numeric_limits<T>::max();
    mid = std::midpoint(min, max);
  }
};

template <typename T>
constexpr void test_cmp_greater_equal1() {
  constexpr Tuple<T> tup;
  assert(!std::cmp_greater_equal(T(0), T(1)));
  assert(!std::cmp_greater_equal(T(1), T(2)));
  assert(!std::cmp_greater_equal(tup.min, tup.max));
  assert(!std::cmp_greater_equal(tup.min, tup.mid));
  assert(!std::cmp_greater_equal(tup.mid, tup.max));
  assert(std::cmp_greater_equal(T(1), T(0)));
  assert(std::cmp_greater_equal(T(10), T(5)));
  assert(std::cmp_greater_equal(tup.max, tup.min));
  assert(std::cmp_greater_equal(tup.mid, tup.min));
  assert(std::cmp_greater_equal(tup.mid, tup.mid));
  assert(std::cmp_greater_equal(tup.min, tup.min));
  assert(std::cmp_greater_equal(tup.max, tup.max));
  assert(std::cmp_greater_equal(tup.max, 1));
  assert(std::cmp_greater_equal(1, tup.min));
  assert(std::cmp_greater_equal(T(-1), T(-1)));
  assert(std::cmp_greater_equal(-2, tup.min) == std::is_signed_v<T>);
  assert(std::cmp_greater_equal(tup.min, -2) == std::is_unsigned_v<T>);
  assert(!std::cmp_greater_equal(-2, tup.max));
  assert(std::cmp_greater_equal(tup.max, -2));
}

template <typename T, typename U>
constexpr void test_cmp_greater_equal2() {
  assert(!std::cmp_greater_equal(T(0), U(1)));
  assert(std::cmp_greater_equal(T(1), U(0)));
  assert(std::cmp_greater_equal(T(0), U(0)));
  assert(std::cmp_greater_equal(T(1), U(1)));
}

constexpr bool test() {
  using signed_and_unsigned = types::concatenate_t<types::signed_integer_types, types::unsigned_integer_types>;
  types::for_each(signed_and_unsigned(), []<class T> { test_cmp_greater_equal1<T>(); });
  types::for_each_in_cartesian_product(signed_and_unsigned(), signed_and_unsigned(), []<class T, class U> {
    test_cmp_greater_equal2<T, U>();
  });
  return true;
}

int main(int, char**) {
  ASSERT_NOEXCEPT(std::cmp_greater_equal(1, 0));
  test();
  static_assert(test());
  return 0;
}
