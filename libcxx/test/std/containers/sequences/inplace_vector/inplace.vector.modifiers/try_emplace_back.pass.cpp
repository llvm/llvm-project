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
// constexpr reference try_emplace_back(Args&&... x);

#include <concepts>
#include <inplace_vector>

#include "../common.h"

struct A {
  int i_;
  double j_;

  constexpr A() = default;
  constexpr explicit A(int i, double j) : i_(i), j_(j) {}

  constexpr A(const A&)            = default;
  constexpr A& operator=(const A&) = default;

  constexpr bool operator==(const A& r) const { return r.i_ == i_ && r.j_ == j_; }
};

constexpr bool test() {
  std::inplace_vector<A, 4> c{A{0, 0.0}};

  for (unsigned i = 1; i < c.capacity(); i++) {
    A a(int(i), double(i * 2));
    std::same_as<std::optional<A&>> decltype(auto) r = c.try_emplace_back(int(i), double(i * 2));
    assert(r.has_value());
    assert(&(*r) == &c.back());
    assert(r.value() == a);
    assert(c.size() == i + 1);
    assert(c.front() == A(0, 0.0));
  }

  assert(c.size() == c.capacity());
  assert_inplace_vector_equal(c, {A{0, 0.0}, A{1, 2.0}, A{2, 4.0}, A{3, 6.0}});
  auto r = c.try_emplace_back(100, 200.0);
  assert(!r);
  assert_inplace_vector_equal(c, {A{0, 0.0}, A{1, 2.0}, A{2, 4.0}, A{3, 6.0}});

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());
#ifndef TEST_HAS_NO_EXCEPTIONS
  ThrowingValue::reset();
  {
    std::inplace_vector<ThrowingValue, 4> c{ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};

    ThrowingValue::throw_after = 0;
    try {
      (void)c.try_emplace_back(2);
      assert(false);
    } catch (int) {
      ThrowingValue::reset();
      assert_inplace_vector_equal(c, {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)});
    }
  }
  { // no initialization occurs if size() == capacity()
    std::inplace_vector<ThrowingValue, 4> c{ThrowingValue(1), ThrowingValue(2), ThrowingValue(3), ThrowingValue(4)};
    ThrowingValue::throw_after = 0;
    try {
      (void)c.try_emplace_back(5);
    } catch (int) {
      assert(false);
    }
    ThrowingValue::reset();
    assert_inplace_vector_equal(c, {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3), ThrowingValue(4)});
  }
#endif

  return 0;
}
