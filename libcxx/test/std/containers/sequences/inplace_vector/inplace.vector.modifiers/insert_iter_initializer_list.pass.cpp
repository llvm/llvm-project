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

// constexpr iterator insert(const_iterator position, initializer_list<T> il);

#include <cassert>
#include <concepts>
#include <initializer_list>
#include <inplace_vector>
#include <ranges>
#include <utility>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 8> c{1, 2, 5};
    std::same_as<typename std::inplace_vector<T, 8>::iterator> decltype(auto) i = c.insert(c.begin() + 2, {3, 4});
    assert(i == c.begin() + 2);
    assert_inplace_vector_equal(c, {1, 2, 3, 4, 5});

    i = c.insert(c.end(), {});
    assert(i == c.end());
    assert_inplace_vector_equal(c, {1, 2, 3, 4, 5});

    i = c.insert(c.begin(), {});
    assert(i == c.begin());
    assert_inplace_vector_equal(c, {1, 2, 3, 4, 5});
  }
  { // N == 0
    std::inplace_vector<T, 0> c;
    auto i = c.insert(c.begin(), {});
    assert(i == c.begin() && c.empty());
  }

  std::initializer_list<T> lists[] = {
      {}, {100}, {100, 101}, {100, 101, 102}, {100, 101, 102, 103}, {100, 101, 102, 103, 104}};
  for (int size = 0; size <= 5; ++size) {
    for (int pos = 0; pos <= size; ++pos) {
      for (std::initializer_list<T> il : lists) {
        const int n = static_cast<int>(il.size());
        if (n > 5 - size)
          continue;
        using C = std::inplace_vector<T, 5>;
        C c(std::from_range, std::views::iota(0, size));
        std::same_as<typename C::iterator> decltype(auto) it = c.insert(c.cbegin() + pos, il);
        assert(it == c.begin() + pos);

        assert(std::cmp_equal(c.size(), size + n));
        assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + pos), std::views::iota(0, pos)));
        assert(std::ranges::equal(std::ranges::subrange(c.begin() + pos, c.begin() + pos + n), il));
        assert(std::ranges::equal(std::ranges::subrange(c.begin() + pos + n, c.end()), std::views::iota(pos, size)));
      }
    }
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    assert(c.insert(c.begin(), {}) == c.begin());
    assert(c.empty());
    assert(c.insert(c.begin(), {1}) == c.begin());
    assert_inplace_vector_equal(c, {1});
    assert(c.insert(c.end(), {}) == c.end());
    assert_inplace_vector_equal(c, {1});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // N == 1
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.insert(c.begin(), {2}); });
    assert_inplace_vector_equal(c, {1});
  }

  // [inplace.vector.overview]/4: bad_alloc when the result would exceed the capacity, with no effects.
  for (int pos = 0; pos <= 4; ++pos) {
    std::inplace_vector<int, 5> c{0, 1, 2, 3};
    assert_throws_bad_alloc([&] { c.insert(c.begin() + pos, {100, 101}); });
    assert_throws_bad_alloc([&] { c.insert(c.begin() + pos, {100, 101, 102, 103, 104, 105, 106}); });
    assert_inplace_vector_equal(c, {0, 1, 2, 3});
  }

  const std::initializer_list<ThrowingValue> il = {ThrowingValue(100), ThrowingValue(101)};
  for_each_throw_point(
      [] {
        return std::inplace_vector<ThrowingValue, 6>{
            ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
      },
      [&](auto& c) { c.insert(c.begin() + 2, il); },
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
