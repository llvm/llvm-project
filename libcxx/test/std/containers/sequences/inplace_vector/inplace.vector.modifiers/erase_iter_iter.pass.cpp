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
#include <iterator>
#include <ranges>
#include <string>
#include <utility>

#include "../common.h"
#include "MoveOnly.h"
#include "test_macros.h"

template <class T>
constexpr void test_move_only() {
  {
    using C    = std::inplace_vector<T, 4>;
    using Iter = typename C::iterator;

    T arr[] = {T(1), T(2), T(3), T(4)};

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
        assert_inplace_vector_equal(v, arr);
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

        assert_inplace_vector_equal(v, std::ranges::subrange(arr + i, std::end(arr)));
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

        assert_inplace_vector_equal(v, std::ranges::subrange(arr, arr + i));
      }
    }
  }
}

template <typename T>
constexpr bool tests() {
  // Erase every range [first, last) of {0, 1, 2, 3, 4}: empty, single-element, multi-element and the
  // full range, at the beginning, in the middle and at the end.
  for (int first = 0; first <= 5; ++first) {
    for (int last = first; last <= 5; ++last) {
      using C = std::inplace_vector<T, 5>;
      C c(std::from_range, std::views::iota(0, 5));
      std::same_as<typename C::iterator> decltype(auto) it = c.erase(c.cbegin() + first, c.cbegin() + last);
      assert(it == c.begin() + first);

      assert(std::cmp_equal(c.size(), 5 - (last - first)));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + first), std::views::iota(0, first)));
      assert(std::ranges::equal(std::ranges::subrange(c.begin() + first, c.end()), std::views::iota(last, 5)));
    }
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      std::inplace_vector<std::string, 5> c{"a", std::string(100, 'b'), "c", "d", "e"};
      auto it = c.erase(c.begin() + 1, c.begin() + 3);
      assert(it == c.begin() + 1);
      assert_inplace_vector_equal(c, {"a", "d", "e"});
      it = c.erase(c.begin(), c.end());
      assert(it == c.end() && c.empty());
    }

    test_move_only<MoveOnly>();
    test_move_only<TrivialMoveOnly>();
  }

  { // N == 1
    std::inplace_vector<T, 1> c{1};
    auto it = c.erase(c.begin(), c.begin());
    assert(it == c.begin());
    assert_inplace_vector_equal(c, {1});
    it = c.erase(c.begin(), c.end());
    assert(it == c.end());
    assert(c.empty());
  }

  { // N == 0: erasing the empty range
    std::inplace_vector<T, 0> c;
    auto it = c.erase(c.begin(), c.end());
    assert(it == c.end());
  }

  return true;
}

// Complexity: the destructor of T is called once per erased element, and the assignment operator
// of T is called once per element after the erased elements.
void test_complexity() {
  {
    std::initializer_list<TrackDestroys> list{
        TrackDestroys(), TrackDestroys(), TrackDestroys(), TrackDestroys(), TrackDestroys()};
    for (int first = 0; first <= 5; ++first) {
      for (int last = first; last <= 5; ++last) {
        std::inplace_vector<TrackDestroys, 5> c(list);
        TrackDestroys::reset();
        c.erase(c.begin() + first, c.begin() + last);
        assert(std::cmp_equal(TrackDestroys::destroyed, last - first));
      }
    }
  }

  {
    Tracker tracker;
    std::inplace_vector<TrackedAssignment, 5> v{
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
        TrackedAssignment(&tracker),
    };

    // Erasing [1, 3) leaves the 2 elements [3] and [4] after the erased elements.
    v.erase(v.begin() + 1, v.begin() + 3);
    assert(v.size() == 3);
    assert(tracker.copy_assignments + tracker.move_assignments == 2);
  }
}

int main(int, char**) {
  tests<int>();
  static_assert(tests<int>());
  tests<Stringy>();
  tests<AllocatingType>();
  test_complexity();

#ifndef TEST_HAS_NO_EXCEPTIONS
  // There is no exception safety guarantee if T's assignment operator throws.
  for_each_throw_point(
      [] {
        return std::inplace_vector<ThrowingValue, 5>{
            ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3), ThrowingValue(4)};
      },
      [](auto& c) { c.erase(c.begin() + 1, c.begin() + 3); },
      [](auto&, int) {});
#endif
  return 0;
}
