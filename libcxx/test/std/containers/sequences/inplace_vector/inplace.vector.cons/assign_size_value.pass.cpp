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

// constexpr void assign(size_type n, const T& u);

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  std::inplace_vector<T, 8> c{1, 2, 3};
  c.assign(4, 7);
  assert_inplace_vector_equal(c, {7, 7, 7, 7});
  c.assign(1, 8);
  assert_inplace_vector_equal(c, {8});
  c.assign(0, 9);
  assert(c.empty());
  c.assign(8, 1); // fill to capacity
  assert_inplace_vector_equal(c, {1, 1, 1, 1, 1, 1, 1, 1});

  std::inplace_vector<T, 1> one;
  one.assign(1, 7);
  assert_inplace_vector_equal(one, {7});
  one.assign(1, 8);
  assert_inplace_vector_equal(one, {8});
  one.assign(0, 9);
  assert(one.empty());

  std::inplace_vector<T, 0> z;
  z.assign(0, 1);
  assert(z.empty());

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    int alive = 0;
    {
      AliveTracker value(alive, 5);
      std::inplace_vector<AliveTracker, 4> t{AliveTracker(alive, 1), AliveTracker(alive, 2), AliveTracker(alive, 3)};
      t.assign(2, value); // shrink
      assert_inplace_vector_equal(t, {5, 5});
      assert(alive == 3);
      t.assign(4, value); // grow
      assert_inplace_vector_equal(t, {5, 5, 5, 5});
      assert(alive == 5);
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

#ifndef TEST_HAS_NO_EXCEPTIONS
  std::inplace_vector<int, 3> c{1, 2};
  assert_throws_bad_alloc([&] { c.assign(4, 7); });
  std::inplace_vector<int, 1> one{1};
  assert_throws_bad_alloc([&] { one.assign(2, 7); });
  std::inplace_vector<int, 0> z;
  assert_throws_bad_alloc([&] { z.assign(1, 7); });
#endif

  return 0;
}
