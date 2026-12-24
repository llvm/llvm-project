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

// constexpr reference unchecked_push_back(const T& x);
// constexpr reference unchecked_push_back(T&& x);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <ranges>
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
      std::same_as<T&> decltype(auto) r = c.unchecked_push_back(value);
      assert(&r == &c.back());

      assert(std::cmp_equal(c.size(), size + 1));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
      assert(c[size] == 100);
    }

    { // T&&
      std::inplace_vector<T, 5> c(std::from_range, std::views::iota(0, size));
      std::same_as<T&> decltype(auto) r = c.unchecked_push_back(100);
      assert(&r == &c.back());

      assert(std::cmp_equal(c.size(), size + 1));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
      assert(c[size] == 100);
    }
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      std::inplace_vector<MoveOnly, 1> c;
      std::same_as<MoveOnly&> decltype(auto) r = c.unchecked_push_back(MoveOnly(1));
      assert(&r == &c.back());
      assert(c[0].get() == 1);
    }

    {
      TracedCopyMove tracer{};
      std::inplace_vector<TracedCopyMove, 3> c;

      std::same_as<TracedCopyMove&> decltype(auto) r = c.unchecked_push_back(tracer);
      assert(r.constCopy == 1);

      // the argument may refer to an element of the container itself
      std::same_as<TracedCopyMove&> decltype(auto) r2 = c.unchecked_push_back(r);
      assert(r2.constCopy == 2);

      std::same_as<TracedCopyMove&> decltype(auto) r3 = c.unchecked_push_back(std::move(tracer));
      assert(r3.nonConstMove == 1);
    }
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    const T value(1);
    c.unchecked_push_back(value); // const T&
    assert_inplace_vector_equal(c, {1});
    c.clear();
    c.unchecked_push_back(2); // T&&
    assert_inplace_vector_equal(c, {2});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // const T&
    const ThrowingValue value(100);
    std::inplace_vector<ThrowingValue, 5> c{ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    ThrowingValue::throw_after = 0;
    try {
      (void)c.unchecked_push_back(value);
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
      (void)c.unchecked_push_back(std::move(value));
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
