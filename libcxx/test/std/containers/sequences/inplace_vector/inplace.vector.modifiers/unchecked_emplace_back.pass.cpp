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
//   constexpr reference unchecked_emplace_back(Args&&... args);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <ranges>
#include <utility>

#include "../common.h"
#include "test_macros.h"

struct A {
  int i_;
  double j_;

  constexpr A() = default;
  constexpr explicit A(int i, double j) : i_(i), j_(j) {}

  constexpr A(const A&)            = default;
  constexpr A& operator=(const A&) = default;

  constexpr bool operator==(const A& r) const { return r.i_ == i_ && r.j_ == j_; }
};

template <typename T>
constexpr bool test() {
  for (int size = 0; size < 5; ++size) {
    std::inplace_vector<T, 5> c(std::from_range, std::views::iota(0, size));
    std::same_as<T&> decltype(auto) r = c.unchecked_emplace_back(100);
    assert(&r == &c.back());

    assert(std::cmp_equal(c.size(), size + 1));
    assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
    assert(c[size] == 100);
  }

  {
    std::inplace_vector<A, 4> c{A{0, 0.0}};

    for (unsigned i = 1; i < c.capacity(); i++) {
      A a(int(i), double(i * 2));
      std::same_as<A&> decltype(auto) r = c.unchecked_emplace_back(int(i), double(i * 2));
      assert(&r == &c.back());
      assert(r == a);
      assert(c.size() == i + 1);
      assert(c.front() == A(0, 0.0));
    }

    assert(c.size() == c.capacity());
    assert_inplace_vector_equal(c, {A{0, 0.0}, A{1, 2.0}, A{2, 4.0}, A{3, 6.0}});
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    std::same_as<T&> decltype(auto) r = c.unchecked_emplace_back(1);
    assert(&r == &c.back());
    assert_inplace_vector_equal(c, {1});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // no effect
    std::inplace_vector<ThrowingValue, 5> c{ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    ThrowingValue::throw_after = 0;
    try {
      (void)c.unchecked_emplace_back(100);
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
