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

// constexpr iterator erase(const_iterator pos);

#include <cassert>
#include <concepts>
#include <inplace_vector>

#include "../common.h"
#include "MoveOnly.h"
#include "test_macros.h"

template <class T>
constexpr void test() {
  {
    using C    = std::inplace_vector<T, 4>;
    using Iter = typename C::iterator;

    T arr[]        = {T(1), T(2), T(3), T(4)};
    std::span<T> l = arr;

    for (unsigned i = 0; i < C::capacity(); i++) {
      C v;
      v.emplace_back(1);
      v.emplace_back(2);
      v.emplace_back(3);
      v.emplace_back(4);

      std::same_as<Iter> decltype(auto) it = v.erase(v.cbegin() + i);

      if (i == C::capacity() - 1) {
        // if pos refers to the last element, then the end() iterator is returned
        assert(it == v.end());
      } else {
        assert(it == v.cbegin() + i);
      }

      assert_inplace_vector_equal(v, l | std::views::filter([&](const T& x) { return x != T(i + 1); }));
    }
  }
}

constexpr bool tests() {
  test<int>();
  test<char>();
  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    test<MoveOnly>();
    test<TrivialMoveOnly>();
  }

  return true;
}

constexpr bool test_destroys() {
  TrackDestroys::reset();
  {
    std::initializer_list<TrackDestroys> list{
        TrackDestroys(), TrackDestroys(), TrackDestroys(), TrackDestroys(), TrackDestroys()};
    using C = std::inplace_vector<TrackDestroys, 5>;

    for (unsigned i = 0; i < C::capacity(); i++) {
      C c(list);
      TrackDestroys::reset();
      (void)c.erase(c.begin() + i);
      assert(TrackDestroys::destroyed == 1);
    }
  }

  return true;
}

int main(int, char**) {
  tests();
  static_assert(tests());
  test_destroys();
  // static_assert(test_destroys());

  {
    Tracker tracker;
    std::inplace_vector<TrackedAssignment, 5> v{
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
    };

    // Erase element [1] from it. Elements [2] [3] [4] should be shifted, so we should
    // see 3 move assignments (and nothing else).
    v.erase(v.begin() + 1);
    assert(v.size() == 4);
    assert(tracker.copy_assignments == 0);
    assert(tracker.move_assignments == 3);
  }

  return 0;
}
