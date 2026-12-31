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

// constexpr iterator insert(const_iterator position, T&& x);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <ranges>
#include <utility>

#include "../common.h"
#include "MoveOnly.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  for (int size = 0; size < 5; ++size) {
    for (int pos = 0; pos <= size; ++pos) {
      using C = std::inplace_vector<T, 5>;
      C c(std::from_range, std::views::iota(0, size));
      std::same_as<typename C::iterator> decltype(auto) it = c.insert(c.cbegin() + pos, 100);
      assert(it == c.begin() + pos);

      assert(std::cmp_equal(c.size(), size + 1));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + pos), std::views::iota(0, pos)));
      assert(c[pos] == 100);
      assert(std::ranges::equal(std::ranges::subrange(c.begin() + pos + 1, c.end()), std::views::iota(pos, size)));
    }
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      std::inplace_vector<MoveOnly, 5> c;
      c.emplace_back(1);
      c.emplace_back(3);
      MoveOnly m(2);
      auto i = c.insert(c.begin() + 1, std::move(m));
      assert(i == c.begin() + 1);
      assert(c[0].get() == 1);
      assert(c[1].get() == 2);
      assert(c[2].get() == 3);

      MoveOnly m2(0);
      i = c.insert(c.begin(), std::move(m2));
      assert(i == c.begin());
      MoveOnly m3(4);
      i = c.insert(c.end(), std::move(m3));
      assert(i == c.end() - 1);
      assert(c.size() == 5);
      for (int k = 0; k != 5; ++k)
        assert(c[k].get() == k);
    }
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    auto it = c.insert(c.begin(), 1);
    assert(it == c.begin());
    assert_inplace_vector_equal(c, {1});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // N == 1
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.insert(c.begin(), 2); });
    assert_inplace_vector_equal(c, {1});
  }

  for (int pos = 0; pos <= 3; ++pos) {
    std::inplace_vector<int, 3> c{1, 2, 3};
    assert_throws_bad_alloc([&] { c.insert(c.begin() + pos, 100); });
    assert_inplace_vector_equal(c, {1, 2, 3});
  }
  {
    std::inplace_vector<MoveOnly, 1> c;
    c.emplace_back(1);
    MoveOnly m(2);
    assert_throws_bad_alloc([&] { c.insert(c.begin(), std::move(m)); });
    assert(m.get() == 2);
    assert(c.size() == 1 && c[0].get() == 1);
  }

  ThrowingValue x(100);
  for_each_throw_point(
      [] {
        return std::inplace_vector<ThrowingValue, 5>{
            ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
      },
      [&](auto& c) { c.insert(c.begin() + 2, std::move(x)); },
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
