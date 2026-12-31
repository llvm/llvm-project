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

// constexpr reference push_back(const T& x);
// constexpr reference push_back(T&& x);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <ranges>
#include <string>
#include <utility>

#include "../common.h"
#include "copy_move_types.h"
#include "MoveOnly.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  for (int size = 0; size < 5; ++size) {
    { // const T&
      std::inplace_vector<T, 5> c(std::from_range, std::views::iota(0, size));
      const T value                     = 100;
      std::same_as<T&> decltype(auto) r = c.push_back(value);
      assert(&r == &c.back());

      assert(std::cmp_equal(c.size(), size + 1));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
      assert(c[size] == 100);
    }
    { // T&&
      std::inplace_vector<T, 5> c(std::from_range, std::views::iota(0, size));
      std::same_as<T&> decltype(auto) r = c.push_back(100);
      assert(&r == &c.back());

      assert(std::cmp_equal(c.size(), size + 1));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
      assert(c[size] == 100);
    }
  }
  {
    std::inplace_vector<T, 4> c{1, 2, 3};
    c.push_back(c[0]);
    assert_inplace_vector_equal(c, {1, 2, 3, 1});
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    { // T&& with a prvalue and with an xvalue
      std::inplace_vector<MoveOnly, 3> c;
      MoveOnly m(1);
      MoveOnly& r = c.push_back(std::move(m));
      assert(&r == &c.back());
      assert(c.back().get() == 1);
      MoveOnly& r2 = c.push_back(MoveOnly(2));
      assert(&r2 == &c.back());
      assert(c.back().get() == 2);
    }
    {
      std::inplace_vector<TracedCopyMove, 2> c;
      TracedCopyMove tracer;
      c.push_back(tracer);
      assert(c.back().constCopy >= 1);
      c.push_back(std::move(tracer));
      assert(c.back().nonConstMove >= 1 && c.back().constCopy == 0 && c.back().nonConstCopy == 0);
    }
    {
      std::inplace_vector<std::string, 3> c;
      std::string s(100, 'a');
      c.push_back(s);
      c.push_back(std::move(s));
      c.push_back(c[0]);
      assert_inplace_vector_equal(c, {std::string(100, 'a'), std::string(100, 'a'), std::string(100, 'a')});
    }
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    const T value(1);
    c.push_back(value); // const T&
    assert_inplace_vector_equal(c, {1});
    c.clear();
    c.push_back(2); // T&&
    assert_inplace_vector_equal(c, {2});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // N == 1
    std::inplace_vector<int, 1> c{1};
    assert_throws_bad_alloc([&] { c.push_back(2); });
    assert_inplace_vector_equal(c, {1});
  }

  {
    std::inplace_vector<int, 5> c(std::from_range, std::views::iota(0, 5));
    const int value = 100;
    assert_throws_bad_alloc([&] { c.push_back(value); });
    assert_throws_bad_alloc([&] { c.push_back(100); });
    assert_inplace_vector_equal(c, {0, 1, 2, 3, 4});
  }
  {
    std::inplace_vector<int, 0> c;
    const int value = 100;
    assert_throws_bad_alloc([&] { c.push_back(value); });
    assert_throws_bad_alloc([&] { c.push_back(100); });
    assert(c.empty());
  }

  { // const T&
    const ThrowingValue value(100);
    std::inplace_vector<ThrowingValue, 5> c{ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    ThrowingValue::throw_after = 0;
    try {
      c.push_back(value);
      assert(false);
    } catch (int) {
    }
    ThrowingValue::throw_after = -1;
    assert_inplace_vector_equal(c, {0, 1, 2, 3});
  }
  { // T&&
    ThrowingValue value(100);
    std::inplace_vector<ThrowingValue, 5> c{ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    ThrowingValue::throw_after = 0;
    try {
      c.push_back(std::move(value));
      assert(false);
    } catch (int) {
    }
    ThrowingValue::throw_after = -1;
    assert_inplace_vector_equal(c, {0, 1, 2, 3});
  }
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
