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
//   constexpr reference emplace_back(Args&&... args);

#include <cassert>
#include <concepts>
#include <inplace_vector>

#include "../common.h"
#include "test_macros.h"

struct A {
  int i;
  int j;

  constexpr A() = default;
  constexpr explicit A(int ii, int jj) : i(ii), j(jj) {}
  constexpr bool operator==(const A& other) const = default;
};

constexpr bool test() {
  {
    std::inplace_vector<A, 1> c{};
    std::same_as<A&> decltype(auto) r = c.emplace_back(2, 4);
    assert(c.size() == 1);
    assert(&r == &c.back());
    assert(c[0] == A(2, 4));
  }
  {
    A first(0, 0);
    std::inplace_vector<A, 5> c{first};

    for (int i = 1; i < static_cast<int>(c.capacity()); i++) {
      std::same_as<A&> decltype(auto) r = c.emplace_back(i, i * 2);
      assert(&r == &c.back());
      assert(c.front() == first);
      assert(c.back().i == i);
      assert(c.back().j == i * 2);
    }

    assert_inplace_vector_equal(c, {A{0, 0}, A{1, 2}, A{2, 4}, A{3, 6}, A{4, 8}});
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

#ifndef TEST_HAS_NO_EXCEPTIONS
  {
    std::inplace_vector<int, 0> c;
    assert_throws_bad_alloc([&] { c.emplace_back(1); });
  }
  {
    std::inplace_vector<int, 2> c{1, 2};
    assert_throws_bad_alloc([&] { c.emplace_back(3); });
    assert_inplace_vector_equal(c, {1, 2});
  }

  ThrowingValue::reset();
  {
    std::inplace_vector<ThrowingValue, 1> c;

    ThrowingValue::throw_after = 0;
    try {
      (void)c.emplace_back(2);
      assert(false);
    } catch (int) {
      ThrowingValue::reset();
      assert(c.size() == 0);
    }
  }

  ThrowingValue::reset();
  {
    std::inplace_vector<ThrowingValue, 2> c{ThrowingValue(1)};

    ThrowingValue::throw_after = 0;
    try {
      (void)c.emplace_back(2);
      assert(false);
    } catch (int) {
      ThrowingValue::reset();
      assert_inplace_vector_equal(c, {ThrowingValue(1)});
    }
  }
#endif

  return 0;
}
