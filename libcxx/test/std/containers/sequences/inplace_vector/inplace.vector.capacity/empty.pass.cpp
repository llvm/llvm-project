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

// constexpr bool empty() const noexcept;

#include <cassert>
#include <inplace_vector>
#include <utility>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 0> c;
    ASSERT_NOEXCEPT(c.empty());
    ASSERT_SAME_TYPE(bool, decltype(c.empty()));
    assert(std::as_const(c).empty());
  }

  {
    std::inplace_vector<T, 4> c;
    ASSERT_NOEXCEPT(c.empty());
    ASSERT_SAME_TYPE(bool, decltype(c.empty()));
    assert(c.empty());
    assert(std::as_const(c).empty());
    c.push_back(1);
    assert(!c.empty());
    c.clear();
    assert(c.empty());
    assert(std::as_const(c).empty());
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    assert(c.empty());
    c.push_back(1);
    assert(!c.empty());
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
