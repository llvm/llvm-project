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

#include "../common.h"
#include "test_macros.h"

template <typename T>
constexpr bool test() {
  using C = std::inplace_vector<T, 8>;
  ASSERT_NOEXCEPT(C::shrink_to_fit());

  C c{1, 2, 3};

  auto* data = c.data();
  C::shrink_to_fit();

  assert(c.size() == 3);
  assert(c.capacity() == 8);
  assert(c.data() == data);

  ASSERT_SAME_TYPE(void, decltype(C::shrink_to_fit()));

  { // N == 0
    using Z = std::inplace_vector<T, 0>;
    ASSERT_NOEXCEPT(Z::shrink_to_fit());
    Z z;
    Z::shrink_to_fit();
    assert(z.empty());
  }

  { // N == 1
    using O = std::inplace_vector<T, 1>;
    O empty;
    O::shrink_to_fit();
    assert(empty.empty());
    O one{1};
    O::shrink_to_fit();
    assert_inplace_vector_equal(one, {1});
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
