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

// friend constexpr void swap(inplace_vector& x, inplace_vector& y)
//   noexcept(N == 0 || (is_nothrow_swappable_v<T> && is_nothrow_move_constructible_v<T>));

// Also see inplace.vector.capacity/swap.pass.cpp

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <type_traits>
#include <utility>

#include "../common.h"
#include "test_macros.h"

// Nothrow swappable through a user-provided swap, but with a potentially-throwing move constructor.
struct ThrowingMoveCtorNothrowSwap {
  ThrowingMoveCtorNothrowSwap() = default;
  ThrowingMoveCtorNothrowSwap(ThrowingMoveCtorNothrowSwap&&) noexcept(false) {}
  ThrowingMoveCtorNothrowSwap& operator=(ThrowingMoveCtorNothrowSwap&&) noexcept { return *this; }
  friend void swap(ThrowingMoveCtorNothrowSwap&, ThrowingMoveCtorNothrowSwap&) noexcept {}
};

// Nothrow move constructible, but with a potentially-throwing swap.
struct ThrowingSwapNothrowMoveCtor {
  ThrowingSwapNothrowMoveCtor() = default;
  ThrowingSwapNothrowMoveCtor(ThrowingSwapNothrowMoveCtor&&) noexcept {}
  ThrowingSwapNothrowMoveCtor& operator=(ThrowingSwapNothrowMoveCtor&&) noexcept { return *this; }
  friend void swap(ThrowingSwapNothrowMoveCtor&, ThrowingSwapNothrowMoveCtor&) noexcept(false) {}
};

// noexcept(N == 0 || (is_nothrow_swappable_v<T> && is_nothrow_move_constructible_v<T>))
static_assert(std::is_swappable_v<std::inplace_vector<int, 8>>);
static_assert(std::is_swappable_v<std::inplace_vector<int, 0>>);
static_assert(std::is_nothrow_swappable_v<std::inplace_vector<int, 8>>);
static_assert(std::is_nothrow_swappable_v<std::inplace_vector<int, 0>>);
static_assert(!std::is_nothrow_swappable_v<std::inplace_vector<ThrowingMoveCtorNothrowSwap, 8>>);
static_assert(!std::is_nothrow_swappable_v<std::inplace_vector<ThrowingSwapNothrowMoveCtor, 8>>);
static_assert(std::is_nothrow_swappable_v<std::inplace_vector<ThrowingMoveCtorNothrowSwap, 0>>);
static_assert(std::is_nothrow_swappable_v<std::inplace_vector<ThrowingSwapNothrowMoveCtor, 0>>);

template <typename T>
constexpr bool test() {
  { // ADL swap
    std::inplace_vector<T, 8> c1{1, 2, 3};
    std::inplace_vector<T, 8> c2{4, 5};
    ASSERT_SAME_TYPE(void, decltype(swap(c1, c2)));
    swap(c1, c2);
    assert_inplace_vector_equal(c1, {4, 5});
    assert_inplace_vector_equal(c2, {1, 2, 3});
  }

  { // through std::swap and std::ranges::swap
    std::inplace_vector<T, 8> c1{1, 2, 3};
    std::inplace_vector<T, 8> c2{4, 5};
    std::swap(c1, c2);
    assert_inplace_vector_equal(c1, {4, 5});
    assert_inplace_vector_equal(c2, {1, 2, 3});
    std::ranges::swap(c1, c2);
    assert_inplace_vector_equal(c1, {1, 2, 3});
    assert_inplace_vector_equal(c2, {4, 5});
  }

  { // N == 0
    std::inplace_vector<T, 0> c1;
    std::inplace_vector<T, 0> c2;
    swap(c1, c2);
    assert(c1.empty() && c2.empty());
  }

  { // N == 1
    std::inplace_vector<T, 1> c1{1};
    std::inplace_vector<T, 1> c2{2};
    swap(c1, c2); // full with full
    assert_inplace_vector_equal(c1, {2});
    assert_inplace_vector_equal(c2, {1});
    c2.clear();
    swap(c1, c2); // full with empty
    assert(c1.empty());
    assert_inplace_vector_equal(c2, {2});
    swap(c1, c2); // empty with full
    assert_inplace_vector_equal(c1, {2});
    assert(c2.empty());
  }

  return true;
}

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

  return 0;
}
