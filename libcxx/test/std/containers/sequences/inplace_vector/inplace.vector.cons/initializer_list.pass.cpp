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

// constexpr inplace_vector(initializer_list<T> il);

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  std::inplace_vector<T, 8> c = {1, 2, 3};
  assert_inplace_vector_equal(c, {1, 2, 3});

  std::inplace_vector<T, 3> full{1, 2, 3};
  assert_inplace_vector_equal(full, {1, 2, 3});

  std::inplace_vector<T, 1> one{1};
  assert_inplace_vector_equal(one, {1});

  std::inplace_vector<T, 0> empty_il(std::initializer_list<T>{});
  assert(empty_il.empty());

  return true;
}

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  assert_throws_bad_alloc([] { std::inplace_vector<int, 2> c{1, 2, 3}; });
  assert_throws_bad_alloc([] { std::inplace_vector<int, 1> c{1, 2}; });
  assert_throws_bad_alloc([] { std::inplace_vector<int, 0> c{1}; });
#endif

  return 0;
}
