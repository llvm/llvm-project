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

// constexpr inplace_vector& operator=(initializer_list<T>);

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  using C = std::inplace_vector<T, 8>;
  C c{1, 2, 3};
  ASSERT_SAME_TYPE(C&, decltype(c = {4, 5}));
  C& result = (c = {4, 5});
  assert(&result == &c);
  assert_inplace_vector_equal(c, {4, 5});
  c = {};
  assert(c.empty());

  {
    c = {1, 2, 3, 4, 5, 6, 7, 8}; // fill to capacity
    assert_inplace_vector_equal(c, {1, 2, 3, 4, 5, 6, 7, 8});
  }

  { // N == 1
    std::inplace_vector<T, 1> one;
    one = {1};
    assert_inplace_vector_equal(one, {1});
    one = {2};
    assert_inplace_vector_equal(one, {2});
    one = {};
    assert(one.empty());
  }

  { // N == 0
    std::inplace_vector<T, 0> z;
    std::inplace_vector<T, 0>& zr = (z = {});
    assert(&zr == &z);
    assert(z.empty());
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
  assert_throws_bad_alloc([&] { c = {1, 2, 3, 4}; });
  std::inplace_vector<int, 1> one{1};
  assert_throws_bad_alloc([&] { one = {1, 2}; });
  std::inplace_vector<int, 0> z;
  assert_throws_bad_alloc([&] { z = {1, 2}; });
#endif

  return 0;
}
