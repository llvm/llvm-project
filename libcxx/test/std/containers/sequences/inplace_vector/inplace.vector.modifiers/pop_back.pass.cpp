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

// constexpr void pop_back();
//
// Preconditions: !empty().
// Effects: Destroys the last element; invalidates iterators and references at or after it.

#include <cassert>
#include <inplace_vector>
#include <ranges>

#include "../common.h"
#include "MoveOnly.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  for (int size = 1; size <= 5; ++size) {
    std::inplace_vector<T, 5> c(std::from_range, std::views::iota(0, size));
    ASSERT_SAME_TYPE(void, decltype(c.pop_back()));
    T* data = c.data();
    c.pop_back();
    assert_inplace_vector_equal(c, std::views::iota(0, size - 1));
    if (size > 1) // references to the elements before the erased one are not invalidated
      assert(c.data() == data);
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      int alive = 0;
      std::inplace_vector<AliveTracker, 3> c;
      c.emplace_back(alive, 1);
      c.emplace_back(alive, 2);
      c.emplace_back(alive, 3);
      assert(alive == 3);
      c.pop_back();
      assert(alive == 2);
      assert_inplace_vector_equal(c, {1, 2});
      c.pop_back();
      c.pop_back();
      assert(alive == 0);
    }
    {
      std::inplace_vector<MoveOnly, 2> c;
      c.emplace_back(1);
      c.emplace_back(2);
      c.pop_back();
      assert(c.size() == 1 && c[0].get() == 1);
    }
  }

  { // N == 1
    std::inplace_vector<T, 1> c{1};
    c.pop_back();
    assert(c.empty());
    c.push_back(2); // the storage can be reused
    assert_inplace_vector_equal(c, {2});
  }
  { // N == 2
    std::inplace_vector<T, 2> c{1, 2};
    c.pop_back();
    assert_inplace_vector_equal(c, {1});
    c.pop_back();
    assert(c.empty());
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
