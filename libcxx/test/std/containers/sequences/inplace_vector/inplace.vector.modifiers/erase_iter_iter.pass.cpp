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

// constexpr iterator erase(const_iterator first, const_iterator last);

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

    { // empty ranges
      C v;
      v.emplace_back(1);
      v.emplace_back(2);
      v.emplace_back(3);
      v.emplace_back(4);
      for (unsigned i = 0; i < C::capacity(); i++) {
        auto first = v.cbegin() + i, last = v.cbegin() + i;
        std::same_as<Iter> decltype(auto) it = v.erase(first, last);
        assert(it == last);
        assert_inplace_vector_equal(v, l);
      }
    }

    { // Non-empty range
      for (unsigned i = 0; i < C::capacity(); i++) {
        C v;
        v.emplace_back(1);
        v.emplace_back(2);
        v.emplace_back(3);
        v.emplace_back(4);
        auto last                            = v.cbegin() + i;
        std::same_as<Iter> decltype(auto) it = v.erase(v.cbegin(), last);
        assert(it == v.cbegin());

        assert_inplace_vector_equal(v, std::ranges::subrange(l.begin() + i, l.end()));
      }
    }

    { // if last == end() prior to removal, then the updated end() iterator is returned

      for (unsigned i = 0; i < C::capacity(); i++) {
        C v;
        v.emplace_back(1);
        v.emplace_back(2);
        v.emplace_back(3);
        v.emplace_back(4);
        std::same_as<Iter> decltype(auto) it = v.erase(v.cbegin() + i, v.cend());
        assert(it == v.cend());

        assert_inplace_vector_equal(v, std::ranges::subrange(l.begin(), l.begin() + i));
      }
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
    C c(list);

    for (unsigned i = 0; i < c.capacity(); i++) {
      std::same_as<C::iterator> decltype(auto) it = c.erase(c.begin() + i, c.begin() + i);
      assert(it == c.begin() + i);
      assert_inplace_vector_equal(c, list);
      assert(TrackDestroys::destroyed == 0);
    }
  }

  TrackDestroys::reset();
  {
    std::initializer_list<TrackDestroys> list{
        TrackDestroys(), TrackDestroys(), TrackDestroys(), TrackDestroys(), TrackDestroys()};
    using C = std::inplace_vector<TrackDestroys, 5>;
    for (unsigned i = 0; i < C::capacity(); i++) {
      C c(list);
      TrackDestroys::reset();
      std::same_as<C::iterator> decltype(auto) it = c.erase(c.begin(), c.begin() + i);
      assert(it == c.begin());
      assert_inplace_vector_equal(c, std::ranges::drop_view(list, i));
      assert(TrackDestroys::destroyed == i);
    }
  }
  TrackDestroys::reset();

  return true;
}

int main(int, char**) {
  tests();
  static_assert(tests());
  test_destroys();
  // static_assert(test_destroys());

  {
    // ... the assignment operator of T is called the number of times equal to the number of elements in the vector
    // after the erased elements.

    Tracker tracker;
    std::inplace_vector<TrackedAssignment, 5> v{
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
    };

    assert(tracker.copy_assignments == 0);
    assert(tracker.move_assignments == 0);

    // Erase elements [1] and [2] from it. Elements [3] [4] should be shifted, so we should
    // see 2 move assignments (and nothing else).
    v.erase(v.begin() + 1, v.begin() + 3);
    assert(v.size() == 3);
    assert(tracker.copy_assignments == 0);
    assert(tracker.move_assignments == 2);
  }
  return 0;
}
