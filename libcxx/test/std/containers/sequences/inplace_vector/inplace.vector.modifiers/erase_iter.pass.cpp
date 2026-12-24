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

// constexpr iterator erase(const_iterator position);

#include <cassert>
#include <concepts>
#include <inplace_vector>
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

      assert_inplace_vector_equal(v, arr | std::views::filter([&](const T& x) { return x != T(i + 1); }));
    }
  }
}

template <typename T>
constexpr bool tests() {
  // Erase every position of {0, 1, ..., size - 1}, for every non-zero size.
  for (int size = 1; size <= 5; ++size) {
    for (int pos = 0; pos < size; ++pos) {
      using C = std::inplace_vector<T, 5>;
      C c(std::from_range, std::views::iota(0, size));
      std::same_as<typename C::iterator> decltype(auto) it = c.erase(c.cbegin() + pos);
      assert(it == c.begin() + pos);

      assert(std::cmp_equal(c.size(), size - 1));
      assert(std::ranges::equal(std::ranges::subrange(c.begin(), c.begin() + pos), std::views::iota(0, pos)));
      assert(std::ranges::equal(std::ranges::subrange(c.begin() + pos, c.end()), std::views::iota(pos + 1, size)));
    }
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      std::inplace_vector<std::string, 4> c{"a", std::string(100, 'b'), "c", "d"};
      auto it = c.erase(c.begin());
      assert(it == c.begin());
      assert_inplace_vector_equal(c, {std::string(100, 'b'), "c", "d"});
      it = c.erase(c.end() - 1);
      assert(it == c.end());
      assert_inplace_vector_equal(c, {std::string(100, 'b'), "c"});
    }

    test_move_only<MoveOnly>();
    test_move_only<TrivialMoveOnly>();
  }

  { // N == 1
    std::inplace_vector<T, 1> c{1};
    auto it = c.erase(c.begin());
    assert(it == c.end());
    assert(c.empty());
  }
  { // N == 2
    std::inplace_vector<T, 2> c{1, 2};
    auto it = c.erase(c.begin());
    assert(it == c.begin());
    assert_inplace_vector_equal(c, {2});
    it = c.erase(c.begin());
    assert(it == c.end());
    assert(c.empty());
  }

  return true;
}

// Complexity: the destructor of T is called once (for the erased element), and the assignment
// operator of T is called once per element after the erased element.
void test_complexity() {
  {
    std::initializer_list<TrackDestroys> list{
        TrackDestroys(), TrackDestroys(), TrackDestroys(), TrackDestroys(), TrackDestroys()};
    for (int pos = 0; pos < 5; ++pos) {
      std::inplace_vector<TrackDestroys, 5> c(list);
      TrackDestroys::reset();
      c.erase(c.begin() + pos);
      assert(TrackDestroys::destroyed == 1);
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

    // Erasing element [1] leaves the 3 elements [2], [3] and [4] after it.
    v.erase(v.begin() + 1);
    assert(v.size() == 4);
    assert(tracker.copy_assignments + tracker.move_assignments == 3);
  }
}

int main(int, char**) {
  tests<int>();
  static_assert(tests<int>());
  tests<Stringy>();
  tests<AllocatingType>();
  test_complexity();

#ifndef TEST_HAS_NO_EXCEPTIONS
  // There is no exception guarantee for the inplace_vector if an assignment operator throws.
  for_each_throw_point(
      [] {
        return std::inplace_vector<ThrowingValue, 5>{
            ThrowingValue(0), ThrowingValue(1), ThrowingValue(2), ThrowingValue(3)};
      },
      [](auto& c) { c.erase(c.begin() + 1); },
      [](auto&, int) {});
#endif

  return 0;
}
