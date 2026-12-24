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

// constexpr void resize(size_type sz);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <inplace_vector>
#include <ranges>
#include <utility>

#include "../common.h"
#include "test_macros.h"

struct DefaultValue {
  int value                                            = 42;
  constexpr bool operator==(const DefaultValue&) const = default;
};

struct DefaultTracked {
  static inline int alive = 0;
  int value               = 7;

  DefaultTracked() { ++alive; }
  DefaultTracked(const DefaultTracked& other) : value(other.value) { ++alive; }
  DefaultTracked& operator=(const DefaultTracked&) = default;
  ~DefaultTracked() { --alive; }
};

template <typename T>
constexpr bool test() {
  for (int size = 0; size <= 5; ++size) { // test inplace_vectors of size 0..5
    for (int new_size = 0; new_size <= 5; ++new_size) {
      auto range = std::views::iota(1, size + 1);
      std::inplace_vector<T, 5> c(std::from_range, range);
      c.resize(new_size);

      int kept = std::min(size, new_size);
      assert(std::cmp_equal(c.size(), new_size));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + kept), std::views::iota(1, kept + 1)));
      assert(std::ranges::all_of(std::ranges::subrange(c.begin() + kept, c.end()), [](const T& v) { return v == 0; }));
    }
  }

  { // capacity 1
    std::inplace_vector<T, 1> c;
    c.resize(1);
    assert_inplace_vector_equal(c, {0});
    c[0] = 5;
    c.resize(1);
    assert_inplace_vector_equal(c, {5});
    c.resize(0);
    assert(c.empty());
  }

  {
    std::inplace_vector<T, 5> c{1, 2, 3};
    ASSERT_NOT_NOEXCEPT(c.resize(4));
    ASSERT_SAME_TYPE(void, decltype(c.resize(4)));
    c.resize(5);
    assert_inplace_vector_equal(c, {1, 2, 3, 0, 0});
    c.resize(2);
    assert_inplace_vector_equal(c, {1, 2});
    c.resize(0);
    assert(c.empty());
  }

  {
    std::inplace_vector<T, 5> c{1, 2, 3};
    c.resize(3);
    assert_inplace_vector_equal(c, {1, 2, 3});
  }

  {
    std::inplace_vector<T, 5> c{1, 2, 3, 4, 5};
    c.resize(1);
    assert_inplace_vector_equal(c, {1});
    c.resize(5);
    assert_inplace_vector_equal(c, {1, 0, 0, 0, 0});
  }

  { // N == 0
    std::inplace_vector<T, 0> c;
    c.resize(0);
    assert(c.empty());
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      std::inplace_vector<DefaultValue, 4> c;
      c.resize(2);
      assert(c.size() == 2);
      assert(c[0].value == 42 && c[1].value == 42);
      c[0].value = 1;
      c.resize(4);
      assert(c.size() == 4);
      assert(c[0].value == 1 && c[1].value == 42 && c[2].value == 42 && c[3].value == 42);
    }

    DefaultTracked::alive = 0;
    { // verify that sizing down destroys elements in the tail
      std::inplace_vector<DefaultTracked, 5> c;
      c.resize(4);
      assert(DefaultTracked::alive == 4);
      c.resize(1);
      assert(DefaultTracked::alive == 1);
      c.resize(5);
      assert(DefaultTracked::alive == 5);
      for (const auto& e : c)
        assert(e.value == 7);
      c.resize(0);
      assert(DefaultTracked::alive == 0);
    }
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // resize > capacity
    std::inplace_vector<int, 5> c{1, 2, 3};
    assert_throws_bad_alloc([&] { c.resize(6); });
    assert_inplace_vector_equal(c, {1, 2, 3});
  }

  {
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.resize(2); });
    assert_inplace_vector_equal(c, {1});
  }

  {
    std::inplace_vector<int, 0> c;
    assert_throws_bad_alloc([&] { c.resize(1); });
    assert(c.empty());
  }

  // make sure there's no effect when one object's constructor throws,
  // no matter how many objects were successfully constructed previously
  for_each_throw_point([] { return std::inplace_vector<ThrowingValue, 5>{ThrowingValue(0), ThrowingValue(1)}; },
                       [](auto& c) { c.resize(5); },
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
