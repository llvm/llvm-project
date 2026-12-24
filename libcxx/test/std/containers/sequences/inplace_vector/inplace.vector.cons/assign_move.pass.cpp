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

// constexpr inplace_vector& operator=(inplace_vector&& other)
//   noexcept(N == 0 || (is_nothrow_move_assignable_v<T> && is_nothrow_move_constructible_v<T>));

#include <algorithm>
#include <cassert>
#include <inplace_vector>
#include <ranges>
#include <type_traits>
#include <utility>

#include "../common.h"
#include "MoveOnly.h"
#include "test_macros.h"

struct ThrowingMoveCtorOnly {
  ThrowingMoveCtorOnly() = default;
  ThrowingMoveCtorOnly(ThrowingMoveCtorOnly&&) noexcept(false) {}
  ThrowingMoveCtorOnly& operator=(ThrowingMoveCtorOnly&&) noexcept { return *this; }
};

struct ThrowingMoveAssignOnly {
  ThrowingMoveAssignOnly()                                  = default;
  ThrowingMoveAssignOnly(ThrowingMoveAssignOnly&&) noexcept = default;
  ThrowingMoveAssignOnly& operator=(ThrowingMoveAssignOnly&&) noexcept(false) { return *this; }
};

template <typename T>
constexpr bool test() {
  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    for (int size = 0; size <= 5; ++size) {
      for (int other_size = 0; other_size <= 5; ++other_size) {
        using C = std::inplace_vector<MoveOnly, 5>;
        C c(std::from_range, std::views::iota(0, size));
        C other(std::from_range, std::views::iota(100, 100 + other_size));
        c = std::move(other);
        assert(std::ranges::equal(c, std::views::iota(100, 100 + other_size), {}, &MoveOnly::get));
      }
    }
  }

  { // assign into a smaller, a bigger and an empty inplace_vector
    using C = std::inplace_vector<T, 4>;

    C smaller{9};
    ASSERT_SAME_TYPE(C&, decltype(smaller = C{}));
    C& result = (smaller = C{1, 2, 3});
    assert(&result == &smaller);
    assert_inplace_vector_equal(smaller, {1, 2, 3});

    C bigger{9, 8, 7, 6};
    bigger = C{1, 2, 3};
    assert_inplace_vector_equal(bigger, {1, 2, 3});

    C empty;
    empty = C{1, 2, 3};
    assert_inplace_vector_equal(empty, {1, 2, 3});

    bigger = C{};
    assert(bigger.empty());
  }
  { // N == 1
    using C = std::inplace_vector<T, 1>;
    C c;
    c = C{1};
    assert_inplace_vector_equal(c, {1});
    c = C{2};
    assert_inplace_vector_equal(c, {2});
    c = C{};
    assert(c.empty());
  }
  { // N == 0
    using C = std::inplace_vector<T, 0>;
    C c;
    C& result = (c = C{});
    assert(&result == &c);
    assert(c.empty());
  }

  { // noexcept(N == 0 || (is_nothrow_move_assignable_v<T> && is_nothrow_move_constructible_v<T>))
    ASSERT_NOEXCEPT(std::declval<std::inplace_vector<int, 8>&>() = std::declval<std::inplace_vector<int, 8>&&>());

    // both the move constructor and the move assignment of T must be noexcept
    static_assert(!std::is_nothrow_move_assignable_v<std::inplace_vector<ThrowingMoveCtorOnly, 8>>);
    static_assert(!std::is_nothrow_move_assignable_v<std::inplace_vector<ThrowingMoveAssignOnly, 8>>);
    static_assert(std::is_nothrow_move_assignable_v<std::inplace_vector<ThrowingMoveCtorOnly, 0>>);
    static_assert(std::is_nothrow_move_assignable_v<std::inplace_vector<ThrowingMoveAssignOnly, 0>>);
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  auto make = [] {
    return std::pair{std::inplace_vector<ThrowingValue, 5>{ThrowingValue(0), ThrowingValue(1)},
                     std::inplace_vector<ThrowingValue, 5>{
                         ThrowingValue(100), ThrowingValue(101), ThrowingValue(102), ThrowingValue(103)}};
  };

  // The state of the inplace_vector after throw is unspecified.
  for_each_throw_point(
      make,
      [](auto& p) {
        auto& [c, other] = p;
        c                = std::move(other);
      },
      [](auto&, int) {});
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
