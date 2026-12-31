//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26
// UNSUPPORTED: libcpp-has-no-experimental-inplace-vector

// <inplace_vector>

// constexpr iterator insert(const_iterator position, const T& x);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <ranges>
#include <string>
#include <utility>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  for (int size = 0; size < 5; ++size) {
    for (int pos = 0; pos <= size; ++pos) {
      using C = std::inplace_vector<T, 5>;
      C c(std::from_range, std::views::iota(0, size));
      const T x                                            = 100;
      std::same_as<typename C::iterator> decltype(auto) it = c.insert(c.cbegin() + pos, x);
      assert(it == c.begin() + pos);

      assert(std::cmp_equal(c.size(), size + 1));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + pos), std::views::iota(0, pos)));
      assert(c[pos] == 100);
      assert(std::ranges::equal(std::ranges::subrange(c.begin() + pos + 1, c.end()), std::views::iota(pos, size)));
    }
  }

  {
    std::inplace_vector<T, 8> c{1, 2, 3};
    c.insert(c.begin(), c.back());
    assert_inplace_vector_equal(c, {3, 1, 2, 3});
    c.insert(c.begin() + 1, c[2]);
    assert_inplace_vector_equal(c, {3, 2, 1, 2, 3});
    c.insert(c.end(), c.front());
    assert_inplace_vector_equal(c, {3, 2, 1, 2, 3, 3});
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    std::inplace_vector<std::string, 4> c{"a", "c"};
    const std::string b(100, 'b');
    c.insert(c.begin() + 1, b);
    c.insert(c.begin(), c[2]);
    assert_inplace_vector_equal(c, {"c", "a", b, "c"});
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    const T x(1);
    auto it = c.insert(c.begin(), x);
    assert(it == c.begin());
    assert_inplace_vector_equal(c, {1});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // N == 1
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.insert(c.begin(), c.front()); });
    assert_inplace_vector_equal(c, {1});
  }

  for (int pos = 0; pos <= 3; ++pos) {
    std::inplace_vector<int, 3> c{1, 2, 3};
    int x = 100;
    assert_throws_bad_alloc([&] { c.insert(c.begin() + pos, x); });
    assert_inplace_vector_equal(c, {1, 2, 3});
  }

  const ThrowingValue x(100);
  for_each_throw_point(
      [] {
        return std::inplace_vector<ThrowingValue, 5>{
            ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
      },
      [&](auto& c) { c.insert(c.begin() + 2, x); },
      [](auto& c, int) { assert(c.size() >= 2 && c[0] == 0 && c[1] == 1); });
}
#endif

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_exceptions();
#endif

  return 0;
}
