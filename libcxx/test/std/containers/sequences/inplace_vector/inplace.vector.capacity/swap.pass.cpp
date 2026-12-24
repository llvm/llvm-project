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

// constexpr void swap(inplace_vector& x)
//   noexcept(N == 0 || (is_nothrow_swappable_v<T> && is_nothrow_move_constructible_v<T>));

#include <cassert>
#include <inplace_vector>
#include <utility>

#include "../common.h"
#include "MoveOnly.h"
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

template <typename T>
constexpr bool test() {
  { // N == 0
    std::inplace_vector<T, 0> c1;
    std::inplace_vector<T, 0> c2;
    c1.swap(c2);
    assert(c1.empty() && c2.empty());
  }

  { // N == 1
    std::inplace_vector<T, 1> c1{1};
    std::inplace_vector<T, 1> c2{2};
    c1.swap(c2); // full with full
    assert_inplace_vector_equal(c1, {2});
    assert_inplace_vector_equal(c2, {1});
    c2.clear();
    c1.swap(c2); // full with empty
    assert(c1.empty());
    assert_inplace_vector_equal(c2, {2});
    c1.swap(c2); // empty with full
    assert_inplace_vector_equal(c1, {2});
    assert(c2.empty());
  }

  {
    using C = std::inplace_vector<T, 4>;
    ASSERT_SAME_TYPE(void, decltype(std::declval<C&>().swap(std::declval<C&>())));
    {
      C c1{1, 2};
      C c2{3, 4, 5, 6};
      c1.swap(c2); // smaller with bigger
      assert_inplace_vector_equal(c1, {3, 4, 5, 6});
      assert_inplace_vector_equal(c2, {1, 2});
      c1.swap(c2); // bigger with smaller
      assert_inplace_vector_equal(c1, {1, 2});
      assert_inplace_vector_equal(c2, {3, 4, 5, 6});
    }
    {
      C c1{1, 2};
      C c2{3, 4};
      c1.swap(c2); // equal sizes
      assert_inplace_vector_equal(c1, {3, 4});
      assert_inplace_vector_equal(c2, {1, 2});
    }
    {
      C c1;
      C c2{1, 2, 3, 4};
      c1.swap(c2); // empty with full
      assert_inplace_vector_equal(c1, {1, 2, 3, 4});
      assert(c2.empty());
      c1.swap(c2); // full with empty
      assert(c1.empty());
      assert_inplace_vector_equal(c2, {1, 2, 3, 4});
    }
    {
      C c1;
      C c2;
      c1.swap(c2); // both empty
      assert(c1.empty() && c2.empty());
    }
    {
      C c{1, 2, 3};
      c.swap(c); // self-swap
      assert_inplace_vector_equal(c, {1, 2, 3});
    }
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    { // no element is leaked or destroyed twice
      int alive = 0;
      {
        std::inplace_vector<AliveTracker, 5> c1;
        std::inplace_vector<AliveTracker, 5> c2;
        for (int i = 1; i <= 2; ++i)
          c1.emplace_back(alive, i);
        for (int i = 3; i <= 7; ++i)
          c2.emplace_back(alive, i);
        c1.swap(c2);
        assert_inplace_vector_equal(c1, {3, 4, 5, 6, 7});
        assert_inplace_vector_equal(c2, {1, 2});
        assert(alive == 7);
        c1.swap(c2);
        assert_inplace_vector_equal(c1, {1, 2});
        assert_inplace_vector_equal(c2, {3, 4, 5, 6, 7});
        assert(alive == 7);
      }
      assert(alive == 0);
    }
    { // LWG4151: only Cpp17MoveConstructible and swappable elements are required
      std::inplace_vector<MoveOnly, 4> c1;
      c1.emplace_back(1);
      std::inplace_vector<MoveOnly, 4> c2;
      c2.emplace_back(2);
      c2.emplace_back(3);
      c1.swap(c2);
      assert(c1.size() == 2 && c1[0].get() == 2 && c1[1].get() == 3);
      assert(c2.size() == 1 && c2[0].get() == 1);
    }
  }

  { // noexcept(N == 0 || (is_nothrow_swappable_v<T> && is_nothrow_move_constructible_v<T>))
    using I0 = std::inplace_vector<int, 0>;
    using I4 = std::inplace_vector<int, 4>;
    using M0 = std::inplace_vector<ThrowingMoveCtorNothrowSwap, 0>;
    using M4 = std::inplace_vector<ThrowingMoveCtorNothrowSwap, 4>;
    using S0 = std::inplace_vector<ThrowingSwapNothrowMoveCtor, 0>;
    using S4 = std::inplace_vector<ThrowingSwapNothrowMoveCtor, 4>;
    ASSERT_NOEXCEPT(std::declval<I0&>().swap(std::declval<I0&>()));
    ASSERT_NOEXCEPT(std::declval<I4&>().swap(std::declval<I4&>()));
    ASSERT_NOEXCEPT(std::declval<M0&>().swap(std::declval<M0&>()));
    ASSERT_NOEXCEPT(std::declval<S0&>().swap(std::declval<S0&>()));
    ASSERT_NOT_NOEXCEPT(std::declval<M4&>().swap(std::declval<M4&>()));
    ASSERT_NOT_NOEXCEPT(std::declval<S4&>().swap(std::declval<S4&>()));
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  // The state of the inplace_vectors is unspecified after a throw, so all we can really assert is that the exception bubbles up.
  for (int n1 = 0; n1 <= 3; ++n1) {
    for (int n2 = 0; n2 <= 3; ++n2) {
      auto make = [=] {
        std::pair<std::inplace_vector<ThrowingValue, 3>, std::inplace_vector<ThrowingValue, 3>> p;
        for (int i = 0; i != n1; ++i)
          p.first.emplace_back(1 + i);
        for (int i = 0; i != n2; ++i)
          p.second.emplace_back(10 + i);
        return p;
      };
      for_each_throw_point(
          make,
          [](auto& p) {
            auto& [c1, c2] = p;
            c1.swap(c2);
          },
          [](auto&, int) {});
    }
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
