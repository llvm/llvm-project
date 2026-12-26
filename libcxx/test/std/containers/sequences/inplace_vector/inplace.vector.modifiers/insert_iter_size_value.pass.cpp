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

// constexpr iterator insert(const_iterator position, size_type n, const T& x);

#include <cassert>
#include <concepts>
#include <cstddef>
#include <inplace_vector>
#include <ranges>
#include <string>
#include <utility>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 8> c{1, 2, 5};
    std::same_as<typename std::inplace_vector<T, 8>::iterator> decltype(auto) i = c.insert(c.begin() + 2, 2, 3);
    assert(i == c.begin() + 2);
    assert_inplace_vector_equal(c, {1, 2, 3, 3, 5});

    i = c.insert(c.end(), 0, 9);
    assert(i == c.end());
    assert_inplace_vector_equal(c, {1, 2, 3, 3, 5});
  }

  for (int size = 0; size <= 5; ++size) {
    for (int pos = 0; pos <= size; ++pos) {
      for (int n = 0; n <= 5 - size; ++n) {
        using C = std::inplace_vector<T, 5>;
        C c(std::from_range, std::views::iota(0, size));
        std::same_as<typename C::iterator> decltype(auto) it =
            c.insert(c.cbegin() + pos, static_cast<std::size_t>(n), 100);
        assert(it == c.begin() + pos);

        assert(std::cmp_equal(c.size(), size + n));
        assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + pos), std::views::iota(0, pos)));
        assert(std::ranges::equal(
            std::ranges::subrange(c.begin() + pos, c.begin() + pos + n), std::views::repeat(100, n)));
        assert(std::ranges::equal(std::ranges::subrange(c.begin() + pos + n, c.end()), std::views::iota(pos, size)));
      }
    }
  }

  {
    std::inplace_vector<T, 8> c{1, 2, 3};
    c.insert(c.begin(), 2, c.back());
    assert_inplace_vector_equal(c, {3, 3, 1, 2, 3});
    c.insert(c.begin() + 3, 3, c[2]);
    assert_inplace_vector_equal(c, {3, 3, 1, 1, 1, 1, 2, 3});
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    std::inplace_vector<std::string, 5> c{"a", "c"};
    c.insert(c.begin() + 1, 2, std::string(100, 'b'));
    c.insert(c.begin(), 1, c[3]);
    assert_inplace_vector_equal(c, {"c", "a", std::string(100, 'b'), std::string(100, 'b'), "c"});
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    assert(c.insert(c.begin(), 0, 9) == c.begin());
    assert(c.empty());
    assert(c.insert(c.begin(), 1, 1) == c.begin());
    assert_inplace_vector_equal(c, {1});
    assert(c.insert(c.end(), 0, 9) == c.end());
    assert_inplace_vector_equal(c, {1});
  }
  { // N == 0
    std::inplace_vector<T, 0> c;
    assert(c.insert(c.begin(), 0, 9) == c.begin());
    assert(c.empty());
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // N == 1
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.insert(c.begin(), 1, 2); });
    assert_inplace_vector_equal(c, {1});
  }

  for (int pos = 0; pos <= 3; ++pos) {
    for (std::size_t n = 2; n <= 7; ++n) {
      std::inplace_vector<int, 4> c{1, 2, 3};
      assert_throws_bad_alloc([&] { c.insert(c.begin() + pos, n, 9); });
      assert_inplace_vector_equal(c, {1, 2, 3});
    }
  }
  {
    std::inplace_vector<int, 4> c{1, 2, 3};
    assert_throws_bad_alloc([&] { c.insert(c.begin(), static_cast<std::size_t>(-1), 9); });
    assert_inplace_vector_equal(c, {1, 2, 3});
  }

  const ThrowingValue x(100);
  for_each_throw_point(
      [] {
        return std::inplace_vector<ThrowingValue, 6>{
            ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
      },
      [&](auto& c) { c.insert(c.begin() + 2, 2, x); },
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
