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

#include <cassert>
#include <inplace_vector>
#include <memory>

#include "common.h"

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 8> c{1, 2, 3};
    assert(std::to_address(c.begin()) == c.data());
    assert(std::to_address(c.begin() + 1) == c.data() + 1);
    assert(std::to_address(c.end()) == c.data() + c.size());
  }
  {
    const std::inplace_vector<T, 8> c{1, 2, 3};
    assert(std::to_address(c.begin()) == c.data());
    assert(std::to_address(c.begin() + 1) == c.data() + 1);
    assert(std::to_address(c.end()) == c.data() + c.size());
  }

  { // N == 1
    std::inplace_vector<T, 1> c{1};
    assert(std::to_address(c.begin()) == c.data());
    assert(std::to_address(c.end()) == c.data() + 1);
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
