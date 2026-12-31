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

// constexpr void resize(size_type sz, const T& c);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <inplace_vector>
#include <ranges>
#include <utility>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  // Resize {1, 2, ..., size} to every sz that fits with the value 100, for every starting size.
  for (int size = 0; size <= 5; ++size) {
    for (int sz = 0; sz <= 5; ++sz) {
      std::inplace_vector<T, 5> c(std::from_range, std::views::iota(1, size + 1));
      c.resize(sz, 100);

      int kept = std::min(size, sz);
      assert(std::cmp_equal(c.size(), sz));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + kept), std::views::iota(1, kept + 1)));
      assert(
          std::ranges::all_of(std::ranges::subrange(c.begin() + kept, c.end()), [](const T& v) { return v == 100; }));
    }
  }

  { // capacity 1
    std::inplace_vector<T, 1> c;
    c.resize(1, 7);
    assert_inplace_vector_equal(c, {7});
    c.resize(1, 8);
    assert_inplace_vector_equal(c, {7});
    c.resize(0, 8);
    assert(c.empty());
  }

  {
    std::inplace_vector<T, 5> c{1, 2, 3};
    ASSERT_SAME_TYPE(void, decltype(c.resize(1, 1)));
    c.resize(5, 9);
    assert_inplace_vector_equal(c, {1, 2, 3, 9, 9});
    c.resize(2, 7);
    assert_inplace_vector_equal(c, {1, 2});
    c.resize(5, 8);
    assert_inplace_vector_equal(c, {1, 2, 8, 8, 8});
    c.resize(5, 6);
    assert_inplace_vector_equal(c, {1, 2, 8, 8, 8});
    c.resize(0, 6);
    assert(c.empty());
  }

  { // N == 0
    std::inplace_vector<T, 0> c;
    c.resize(0, 1);
    assert(c.empty());
  }

  {
    std::inplace_vector<T, 5> c{1, 2, 3};
    c.resize(5, c[1]);
    assert_inplace_vector_equal(c, {1, 2, 3, 2, 2});
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    { // every element that is constructed is destroyed exactly once
      int alive = 0;
      {
        AliveTracker value(alive, 9);
        std::inplace_vector<AliveTracker, 5> c;
        c.emplace_back(alive, 1);
        c.emplace_back(alive, 2);
        c.emplace_back(alive, 3);
        c.resize(5, value);
        assert_inplace_vector_equal(c, {1, 2, 3, 9, 9});
        assert(alive == 6);
        c.resize(1, value);
        assert_inplace_vector_equal(c, {1});
        assert(alive == 2);
        c.resize(3, c[0]);
        assert_inplace_vector_equal(c, {1, 1, 1});
        assert(alive == 4);
      }
      assert(alive == 0);
    }
    {
      std::inplace_vector<std::string, 4> c{"fee", "fie", "foe"};
      c.resize(4, "fum");
      assert_inplace_vector_equal(c, {"fee", "fie", "foe", "fum"});
    }
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  {
    std::inplace_vector<int, 5> c{1, 2, 3};
    assert_throws_bad_alloc([&] { c.resize(6, -1); });
    assert_inplace_vector_equal(c, {1, 2, 3});
  }
  {
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.resize(2, -1); });
    assert_inplace_vector_equal(c, {1});
  }
  {
    std::inplace_vector<int, 0> c;
    assert_throws_bad_alloc([&] { c.resize(1, -1); });
    assert(c.empty());
  }

  const ThrowingValue value(100);
  // make sure there's no effect when one object's constructor throws,
  // no matter how many objects were successfully constructed previously
  for_each_throw_point([] { return std::inplace_vector<ThrowingValue, 5>{ThrowingValue(0), ThrowingValue(1)}; },
                       [&](auto& c) { c.resize(5, value); },
                       [](auto& c, int) { assert_inplace_vector_equal(c, {0, 1}); });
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
