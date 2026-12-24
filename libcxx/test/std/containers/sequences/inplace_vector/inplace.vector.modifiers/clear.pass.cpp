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

// constexpr void clear() noexcept;

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 4> c{1, 2, 3};
    ASSERT_NOEXCEPT(c.clear());
    ASSERT_SAME_TYPE(decltype(c.clear()), void);
    c.clear();
    assert(c.empty());
  }

  {
    std::inplace_vector<T, 0> c;
    ASSERT_NOEXCEPT(c.clear());
    c.clear();
    assert(c.empty());
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    // Every element is destroyed exactly once.
    int alive = 0;
    {
      std::inplace_vector<AliveTracker, 5> c;
      c.emplace_back(alive, 0);
      c.emplace_back(alive, 1);
      c.emplace_back(alive, 2);
      assert(alive == 3);
      c.clear();
      assert(alive == 0);
      assert(c.empty());
    }
    assert(alive == 0);
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    c.clear();
    assert(c.empty());
    c.push_back(1);
    c.clear();
    assert(c.empty());
    c.push_back(2); // the storage can be reused
    assert_inplace_vector_equal(c, {2});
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
