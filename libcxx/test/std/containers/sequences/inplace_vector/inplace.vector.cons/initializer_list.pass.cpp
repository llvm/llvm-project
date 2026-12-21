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

constexpr bool test() {
  std::inplace_vector<int, 8> c = {1, 2, 3}; // the constructor is not explicit
  assert_inplace_vector_equal(c, {1, 2, 3});

  std::inplace_vector<int, 3> full{1, 2, 3}; // fill to capacity
  assert_inplace_vector_equal(full, {1, 2, 3});

  std::inplace_vector<int, 0> empty_il(std::initializer_list<int>{});
  assert(empty_il.empty());

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

#ifndef TEST_HAS_NO_EXCEPTIONS
  assert_throws_bad_alloc([] { std::inplace_vector<int, 2> c{1, 2, 3}; });
#endif

  return 0;
}
