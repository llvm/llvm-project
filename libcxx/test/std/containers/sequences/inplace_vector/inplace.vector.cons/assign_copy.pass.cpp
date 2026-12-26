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

// constexpr inplace_vector& operator=(const inplace_vector& other);

#include <cassert>
#include <inplace_vector>
#include <ranges>
#include <utility>

#include "../common.h"
#include "test_macros.h"

struct ThrowCopyCtor {
  ThrowCopyCtor(const ThrowCopyCtor&) {}
  ThrowCopyCtor& operator=(const ThrowCopyCtor&) = default;
};

template <typename T>
constexpr bool test() {
  // Assign {100, ..., 100 + other_size - 1} to {0, ..., size - 1}, for every pair of sizes.
  for (int size = 0; size <= 5; ++size) {
    for (int other_size = 0; other_size <= 5; ++other_size) {
      using C = std::inplace_vector<T, 5>;
      C c(std::from_range, std::views::iota(0, size));
      const C other(std::from_range, std::views::iota(100, 100 + other_size));
      ASSERT_SAME_TYPE(C&, decltype(c = other));
      C& result = (c = other);
      assert(&result == &c);
      assert_inplace_vector_equal(c, std::views::iota(100, 100 + other_size));
      assert_inplace_vector_equal(other, std::views::iota(100, 100 + other_size));
    }
  }
  { // self-assignment
    using C = std::inplace_vector<T, 8>;
    C c{1, 2, 3};
    C& self = c;
    c       = self;
    assert_inplace_vector_equal(c, {1, 2, 3});
  }
  { // N == 1
    using C = std::inplace_vector<T, 1>;
    C c;
    const C full{1};
    const C empty;
    c = full;
    assert_inplace_vector_equal(c, {1});
    const C other{2};
    c = other;
    assert_inplace_vector_equal(c, {2});
    c = empty;
    assert(c.empty());
  }
  { // N == 0
    using C = std::inplace_vector<T, 0>;
    C c;
    C other;
    C& result = (c = other);
    assert(&result == &c);
    assert(c.empty());
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    using C   = std::inplace_vector<AliveTracker, 4>;
    int alive = 0;
    {
      C src{AliveTracker(alive, 1), AliveTracker(alive, 2), AliveTracker(alive, 3)};

      C smaller{AliveTracker(alive, 9)};
      smaller = src;
      assert_inplace_vector_equal(smaller, {1, 2, 3});
      assert(alive == 6);

      C bigger{AliveTracker(alive, 9), AliveTracker(alive, 8), AliveTracker(alive, 7), AliveTracker(alive, 6)};
      bigger = src;
      assert_inplace_vector_equal(bigger, {1, 2, 3});
      assert(alive == 9); // the surplus element was destroyed

      C same{AliveTracker(alive, 7), AliveTracker(alive, 8), AliveTracker(alive, 9)};
      same = src;
      assert_inplace_vector_equal(same, {1, 2, 3});
      assert(alive == 12);

      C empty;
      src = empty;
      assert(src.empty());
      assert(alive == 9);

      C& self = smaller;
      smaller = self;
      assert_inplace_vector_equal(smaller, {1, 2, 3});
      assert(alive == 9);
    }
    assert(alive == 0);
  }

  { // copying an element may throw
    using C = std::inplace_vector<ThrowCopyCtor, 4>;
    ASSERT_NOT_NOEXCEPT(std::declval<C>() = std::declval<const C&>());
  }
  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  // Assigning {100, 101, 102, 103} to {0, 1}: whichever element operation throws, no element is
  // leaked and the source is not modified.
  auto make = [] {
    return std::pair{std::inplace_vector<ThrowingValue, 5>{ThrowingValue(0), ThrowingValue(1)},
                     std::inplace_vector<ThrowingValue, 5>{
                         ThrowingValue(100), ThrowingValue(101), ThrowingValue(102), ThrowingValue(103)}};
  };
  for_each_throw_point(
      make,
      [](auto& p) {
        auto& [c, other] = p;
        c                = std::as_const(other);
      },
      [](auto& p, int) { assert_inplace_vector_equal(p.second, {100, 101, 102, 103}); });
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
