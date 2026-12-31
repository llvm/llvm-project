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

// static constexpr size_type max_size() noexcept;

#include <cassert>
#include <inplace_vector>

#include "test_macros.h"

constexpr bool test() {
  {
    using C = std::inplace_vector<int, 0>;
    ASSERT_NOEXCEPT(C::max_size());
    ASSERT_SAME_TYPE(C::size_type, decltype(C::max_size()));
    assert(C::max_size() == 0);
  }
  {
    using C = std::inplace_vector<int, 42>;
    ASSERT_NOEXCEPT(C::max_size());
    ASSERT_SAME_TYPE(C::size_type, decltype(C::max_size()));
    assert(C::max_size() == 42);
  }

  { // N == 1
    using C = std::inplace_vector<int, 1>;
    ASSERT_NOEXCEPT(C::max_size());
    ASSERT_SAME_TYPE(C::size_type, decltype(C::max_size()));
    assert(C::max_size() == 1);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
