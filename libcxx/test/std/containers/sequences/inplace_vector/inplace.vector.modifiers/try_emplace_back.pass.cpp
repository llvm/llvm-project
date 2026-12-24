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
//   constexpr optional<reference> try_emplace_back(Args&&... args);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <optional>
#include <ranges>
#include <utility>

#include "../common.h"
#include "MoveOnly.h"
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

struct DefaultValue {
  int value = 42;
};

template <typename T>
constexpr bool test() {
  // Try to append 100 to {0, 1, ..., size - 1}, for every size up to the capacity.
  for (int size = 0; size <= 5; ++size) {
    std::inplace_vector<T, 5> c(std::from_range, std::views::iota(0, size));
    std::same_as<std::optional<T&>> decltype(auto) r = c.try_emplace_back(100);

    assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + size), std::views::iota(0, size)));
    if (size < 5) {
      assert(r.has_value() && &*r == &c.back());
      assert(std::cmp_equal(c.size(), size + 1));
      assert(c[size] == 100);
    } else {
      assert(!r.has_value());
      assert(c.size() == 5);
    }
  }
  {
    std::inplace_vector<T, 0> c;
    std::same_as<std::optional<T&>> decltype(auto) r = c.try_emplace_back(100);
    assert(!r.has_value());
    assert(c.empty());
  }
  {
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
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    { // no arguments: the element is value-initialized
      std::inplace_vector<DefaultValue, 1> c;
      auto r = c.try_emplace_back();
      assert(r.has_value() && r->value == 42);
      assert(!c.try_emplace_back().has_value());
    }
    { // when there are no effects, the argument is not moved from
      std::inplace_vector<MoveOnly, 1> c;
      c.emplace_back(1);
      MoveOnly m(2);
      assert(!c.try_emplace_back(std::move(m)).has_value());
      assert(m.get() == 2);
      assert(c[0].get() == 1);
    }
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    auto r = c.try_emplace_back(1);
    assert(r.has_value() && &*r == &c.back());
    assert(!c.try_emplace_back(2).has_value());
    assert_inplace_vector_equal(c, {1});
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  { // no initialization occurs if size() == capacity()
    std::inplace_vector<ThrowingValue, 4> c{ThrowingValue(1), ThrowingValue(2), ThrowingValue(3), ThrowingValue(4)};
    ThrowingValue::throw_after = 0;
    try {
      assert(!c.try_emplace_back(5).has_value());
    } catch (int) {
      assert(false);
    }
    ThrowingValue::throw_after = -1;
    assert_inplace_vector_equal(c, {ThrowingValue(1), ThrowingValue(2), ThrowingValue(3), ThrowingValue(4)});
  }

  // Appending to {0, 1, 2, 3}: if initializing the new element throws, there are no effects.
  {
    std::inplace_vector<ThrowingValue, 5> c{ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
    ThrowingValue::throw_after = 0;
    try {
      (void)c.try_emplace_back(100);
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
