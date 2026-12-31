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

// friend constexpr bool operator==(const inplace_vector& x, const inplace_vector& y);

#include <cassert>
#include <concepts>
#include <inplace_vector>

#include "common.h"

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 8> c1;
    std::inplace_vector<T, 8> c2;
    std::same_as<bool> decltype(auto) result = c1 == c2;
    assert(result);
    assert(!(c1 != c2));
  }
  {
    std::inplace_vector<T, 8> c1{1, 2, 3};
    std::inplace_vector<T, 8> c2{1, 2, 3};
    std::inplace_vector<T, 8> c3{1, 2, 4};
    std::inplace_vector<T, 8> c4{1, 2};
    assert(c1 == c2);
    assert(c1 != c3);
    assert(c1 != c4);
  }
  { // N == 1
    std::inplace_vector<T, 1> empty;
    std::inplace_vector<T, 1> c1{1};
    std::inplace_vector<T, 1> c2{1};
    std::inplace_vector<T, 1> c3{2};
    assert(c1 == c2);
    assert(c1 != c3);
    assert(c1 != empty);
  }
  { // N == 0
    std::inplace_vector<T, 0> c1;
    std::inplace_vector<T, 0> c2;
    assert(c1 == c2);
    assert(!(c1 != c2));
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
