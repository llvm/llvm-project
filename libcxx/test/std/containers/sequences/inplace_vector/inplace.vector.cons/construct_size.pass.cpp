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

// constexpr explicit inplace_vector(size_type n);

#include <cassert>
#include <cstddef>
#include <inplace_vector>
#include <type_traits>

#include "../common.h"
#include "test_macros.h"

struct DefaultValue {
  int value = 42;
};

static_assert(std::is_constructible_v<std::inplace_vector<int, 5>, std::size_t>);
static_assert(!std::is_convertible_v<std::size_t, std::inplace_vector<int, 5>>);
static_assert(!std::is_convertible_v<std::size_t, std::inplace_vector<int, 0>>);

template <typename T>
constexpr bool test() {
  {
    std::inplace_vector<T, 0> c(0);
    assert(c.empty());
  }
  { // N == 1
    std::inplace_vector<T, 1> empty(0);
    assert(empty.empty());
    std::inplace_vector<T, 1> c(1);
    assert_inplace_vector_equal(c, {0});
  }
  {
    std::inplace_vector<T, 5> c(0);
    assert(c.empty());
  }
  {
    std::inplace_vector<T, 5> c(3);
    assert_inplace_vector_equal(c, {0, 0, 0});
  }
  {
    std::inplace_vector<T, 5> c(5);
    assert_inplace_vector_equal(c, {0, 0, 0, 0, 0});
  }
  // Elements are default-inserted (value-initialized).
  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    std::inplace_vector<DefaultValue, 4> c(3);
    assert(c.size() == 3);
    for (const auto& e : c)
      assert(e.value == 42);
  }

  return true;
}

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  assert_throws_bad_alloc([] { std::inplace_vector<int, 5> c(6); });
  assert_throws_bad_alloc([] { std::inplace_vector<int, 1> c(2); });
  assert_throws_bad_alloc([] { std::inplace_vector<int, 0> c(1); });
#endif

  return 0;
}
