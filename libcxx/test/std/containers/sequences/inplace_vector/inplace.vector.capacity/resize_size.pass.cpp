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

// constexpr void resize(size_type sz);

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "test_macros.h"

constexpr bool test() {
  {
    std::inplace_vector<int, 5> c{1, 2, 3};
    ASSERT_NOT_NOEXCEPT(c.resize(4));
    c.resize(5);
    assert_inplace_vector_equal(c, {1, 2, 3, 0, 0});
    c.resize(2);
    assert_inplace_vector_equal(c, {1, 2});
    c.resize(0);
    assert(c.empty());
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());
  return 0;
}
