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

// constexpr inplace_vector(const inplace_vector&);

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 8> c;
    std::inplace_vector<T, 8> copy(c);
    assert(copy.empty());
  }
  {
    std::inplace_vector<T, 8> c{1, 2, 3};
    std::inplace_vector<T, 8> copy(c);
    assert_inplace_vector_equal(copy, {1, 2, 3});
    assert_inplace_vector_equal(c, {1, 2, 3});
  }
  { // copy a full, const inplace_vector
    const std::inplace_vector<T, 3> c{1, 2, 3};
    std::inplace_vector<T, 3> copy = c;
    assert_inplace_vector_equal(copy, {1, 2, 3});
    assert(copy == c);
  }
  { // N == 1
    std::inplace_vector<T, 1> empty;
    std::inplace_vector<T, 1> empty_copy(empty);
    assert(empty_copy.empty());
    std::inplace_vector<T, 1> c{1};
    std::inplace_vector<T, 1> copy(c);
    assert_inplace_vector_equal(copy, {1});
    assert_inplace_vector_equal(c, {1});
  }
  { // N == 0
    std::inplace_vector<T, 0> c;
    std::inplace_vector<T, 0> copy(c);
    assert(copy.empty());
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    // non-trivially copyable elements
    int alive = 0;
    {
      std::inplace_vector<AliveTracker, 4> c{AliveTracker(alive, 1), AliveTracker(alive, 2), AliveTracker(alive, 3)};
      std::inplace_vector<AliveTracker, 4> copy(c);
      assert_inplace_vector_equal(copy, {1, 2, 3});
      assert_inplace_vector_equal(c, {1, 2, 3});
      assert(alive == 6);
    }
    assert(alive == 0);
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
