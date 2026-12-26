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

// constexpr size_type size() const noexcept;

#include <cassert>
#include <inplace_vector>
#include <utility>

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 4> c;

    ASSERT_NOEXCEPT(c.size());
    ASSERT_SAME_TYPE(typename std::inplace_vector<T, 4>::size_type, decltype(c.size()));
    assert(std::as_const(c).size() == 0);
    c.push_back(1);
    assert(std::as_const(c).size() == 1);
    c.push_back(2);
    assert(std::as_const(c).size() == 2);
    c.pop_back();
    assert(std::as_const(c).size() == 1);
    c.clear();
    assert(std::as_const(c).size() == 0);
  }

  {
    const std::inplace_vector<T, 0> c;
    assert(c.size() == 0);
  }

  { // N == 1
    std::inplace_vector<T, 1> c;
    assert(c.size() == 0);
    c.push_back(1);
    assert(c.size() == 1);
    c.pop_back();
    assert(c.size() == 0);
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
