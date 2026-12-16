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

// template<class... Args>
//   constexpr iterator emplace(const_iterator position, Args&&... args);

#include <cassert>
#include <concepts>
#include <inplace_vector>

#include "../common.h"
#include "copy_move_types.h"
#include "test_macros.h"

struct A {
  int i;
  int j;

  constexpr A() = default;
  constexpr A(int ii, int jj) : i(ii), j(jj) {}

  constexpr A operator*(int n) const { return A(i * n, j * n); }
  constexpr bool operator==(const A&) const = default;
};

template <typename T, typename... Args>
constexpr bool test_happy(Args... args) {
  T val(args...);
  {
    using C = std::inplace_vector<T, 1>;
    C c;
    std::same_as<typename C::iterator> decltype(auto) i = c.emplace(c.begin(), args...);
    assert_inplace_vector_equal(c, std::initializer_list<T>{T(args...)});
    assert(i == c.begin());
  }
  {
    using C = std::inplace_vector<T, 5>;

    C c{val, val, val};

    {
      std::same_as<typename C::iterator> decltype(auto) i = c.emplace(c.begin() + 1, val * 2);

      assert(i == c.begin() + 1);
      assert(*i == val * 2);
      assert(c.size() == 4);
      assert_inplace_vector_equal(c, {val, val * 2, val, val});
    }
    {
      std::same_as<typename C::iterator> decltype(auto) i = c.emplace(c.begin() + 2, val * 3);
      assert(i == c.begin() + 2);
      assert(*i == val * 3);
      assert_inplace_vector_equal(c, {val, val * 2, val * 3, val, val});
      assert(c.size() == c.capacity());
    }
  }
  {
    using C = std::inplace_vector<T, 5>;
    C c{val};

    for (int i = 1; i < static_cast<int>(c.capacity()); i++) {
      std::same_as<typename C::iterator> decltype(auto) j = c.emplace(c.end(), val * (i + 1));
      assert(j == c.begin() + (c.size() - 1));
      assert(*j == val * (i + 1));
    }

    assert_inplace_vector_equal(c, {val, val * 2, val * 3, val * 4, val * 5});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
constexpr bool test_sad() {
  {
    std::inplace_vector<int, 0> c;
    assert_throws_bad_alloc([&] { c.emplace(c.begin(), 1); });
  }
  {
    std::inplace_vector<int, 2> c{1, 2};
    assert_throws_bad_alloc([&] { c.emplace(c.begin(), 3); });
    assert_inplace_vector_equal(c, {1, 2});
  }

  {
    using C   = std::inplace_vector<ThrowingValue, 3>;
    auto list = {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    C c(list);

    ThrowingValue::reset();
    try { // full, so
      c.emplace(c.begin() + 1, 4);
    } catch (const std::bad_alloc&) {
      assert_inplace_vector_equal(c, list);
    } catch (int) { // full, so the throwing constructor should not be called
      assert(false);
    }
  }

  // If an exception is thrown other than by the copy constructor, move constructor, assignment operator, or move assignment operator of T or by any InputIterator operation, there are no effects
  {
    using C   = std::inplace_vector<ThrowingValue, 4>;
    auto list = {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    C c(list);

    ThrowingValue::reset();
    ThrowingValue::throw_after = 0;
    try {
      c.emplace(c.begin() + 1, 4);
    } catch (int) {
      // threw during args... construction, strong exception guarantee
      ThrowingValue::reset();
      assert_inplace_vector_equal(c, list);
    }
  }
  // Let n be the value of size() before this call for the append_range overload, and distance(begin, position) otherwise.
  // ... Otherwise, if an exception is thrown, then size() >= n and elements in the range begin() + [0, n) are not modified
  {
    using C   = std::inplace_vector<ThrowingValue, 8>;
    auto list = {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    C c(list);
    ThrowingValue::reset();
    ThrowingValue::throw_after = 1;

    auto pos = c.begin() + 1;
    auto sz  = std::distance(c.begin(), pos);

    try {
      c.emplace(pos, 4);
    } catch (int) { // should throw on the 1th element, so only [0, 1) is untouched
      ThrowingValue::reset();
      assert(c[0] == ThrowingValue(1));
      assert(c.size() >= static_cast<C::size_type>(sz));
    }
  }

  {
    using C   = std::inplace_vector<ThrowingValue, 8>;
    auto list = {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    C c(list);
    ThrowingValue::reset();
    ThrowingValue::throw_after = 2;

    auto pos = c.begin() + 2;
    auto sz  = std::distance(c.begin(), pos);

    try {
      c.emplace(pos, 4);
    } catch (int) {
      ThrowingValue::reset();
      assert(c[0] == ThrowingValue(1));
      assert(c[1] == ThrowingValue(2));
      assert(c.size() >= sz);
    }
  }

  {
    using C   = std::inplace_vector<ThrowingValue, 8>;
    auto list = {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    C c(list);
    ThrowingValue::reset();
    ThrowingValue::throw_after = 0;

    auto pos = c.end();
    auto sz  = std::distance(c.begin(), pos);

    try {
      // we threw trying to emplace at the end, the entire vector should be the same
      c.emplace(pos, 4);
    } catch (int) {
      ThrowingValue::reset();
      assert(c.size() >= sz);
      assert_inplace_vector_equal(c, {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)});
    }
  }

  return true;
}
#endif

constexpr bool tests() {
  test_happy<int>(1);
  test_happy<A>(1, 2);
  test_happy<double>(3.0);

  return true;
}
int main(int, char**) {
  tests();
  static_assert(tests());

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_sad();
  // static_assert(test_sad());
#endif

  return 0;
}
