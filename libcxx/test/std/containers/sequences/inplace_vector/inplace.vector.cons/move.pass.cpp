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

// constexpr inplace_vector(inplace_vector&&)
//   noexcept(N == 0 || is_nothrow_move_constructible_v<T>);

#include <cassert>
#include <inplace_vector>
#include <type_traits>
#include <utility>

#include "../common.h"
#include "MoveOnly.h"
#include "test_macros.h"

struct ThrowingMove {
  ThrowingMove() = default;
  ThrowingMove(ThrowingMove&&) noexcept(false) {}
};

struct ThrowingCopyNothrowMove {
  ThrowingCopyNothrowMove() = default;
  ThrowingCopyNothrowMove(const ThrowingCopyNothrowMove&) noexcept(false) {}
  ThrowingCopyNothrowMove(ThrowingCopyNothrowMove&&) noexcept {}
};

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 8> c{1, 2, 3};
    std::inplace_vector<T, 8> moved(std::move(c));
    assert_inplace_vector_equal(moved, {1, 2, 3});
  }
  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    std::inplace_vector<MoveOnly, 8> c;
    c.emplace_back(1);
    c.emplace_back(2);
    std::inplace_vector<MoveOnly, 8> moved(std::move(c));
    assert(moved.size() == 2);
    assert(moved[0].get() == 1);
    assert(moved[1].get() == 2);
  }

  { // N == 1
    std::inplace_vector<T, 1> empty;
    std::inplace_vector<T, 1> empty_moved(std::move(empty));
    assert(empty_moved.empty());
    std::inplace_vector<T, 1> c{1};
    std::inplace_vector<T, 1> moved(std::move(c));
    assert_inplace_vector_equal(moved, {1});
  }

  { // N == 0
    std::inplace_vector<T, 0> c;
    std::inplace_vector<T, 0> moved(std::move(c));
    assert(moved.empty());
  }

  { // empty source
    std::inplace_vector<T, 4> c;
    std::inplace_vector<T, 4> moved = std::move(c);
    assert(moved.empty());
  }
  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    // non-trivially movable elements
    int alive = 0;
    {
      std::inplace_vector<AliveTracker, 4> c{AliveTracker(alive, 1), AliveTracker(alive, 2), AliveTracker(alive, 3)};
      std::inplace_vector<AliveTracker, 4> moved(std::move(c));
      assert_inplace_vector_equal(moved, {1, 2, 3});
      assert(alive == 3 + static_cast<int>(c.size()));
    }
    assert(alive == 0);
  }

  { // noexcept(N == 0 || is_nothrow_move_constructible_v<T>)
    static_assert(std::is_nothrow_move_constructible_v<std::inplace_vector<int, 8>>);
    static_assert(std::is_nothrow_move_constructible_v<std::inplace_vector<ThrowingMove, 0>>);
    static_assert(!std::is_nothrow_move_constructible_v<std::inplace_vector<ThrowingMove, 8>>);
    static_assert(std::is_nothrow_move_constructible_v<std::inplace_vector<ThrowingCopyNothrowMove, 8>>);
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
