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

// static constexpr void shrink_to_fit() noexcept;

#include <cassert>
#include <inplace_vector>

#include "test_macros.h"

constexpr bool test() {
  using C = std::inplace_vector<int, 8>;
  ASSERT_NOEXCEPT(C::shrink_to_fit());

  C c{1, 2, 3};

  auto* data = c.data();
  C::shrink_to_fit();

  assert(c.size() == 3);
  assert(c.capacity() == 8);
  assert(c.data() == data);

  ASSERT_SAME_TYPE(void, decltype(C::shrink_to_fit()));

  { // N == 0
    using Z = std::inplace_vector<int, 0>;
    ASSERT_NOEXCEPT(Z::shrink_to_fit());
    Z z;
    Z::shrink_to_fit();
    assert(z.empty());
    assert(z.data() == nullptr);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
