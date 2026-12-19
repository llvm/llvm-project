//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++26
// UNSUPPORTED: libcpp-has-no-experimental-inplace-vector
// UNSUPPORTED: no-exceptions

// <inplace_vector>

// constexpr void resize(size_type sz, const T& c);

#include <cassert>
#include <inplace_vector>

#include "../common.h"

int main(int, char**) {
  // count > capacity
  {
    std::inplace_vector<int, 1> c;
    c.emplace_back(1);
    assert_throws_bad_alloc([&] { c.resize(2, -1); });
    assert(c.size() == 1);
    assert_inplace_vector_equal(c, {1});
  }

  {
    std::inplace_vector<int, 4> c{1, 2, 3};
    assert_throws_bad_alloc([&] { c.resize(5, -1); });
    assert(c.size() == 3);
    assert_inplace_vector_equal(c, {1, 2, 3});
  }

  ThrowingValue::reset();
  { // test copy insertable exception
    std::inplace_vector<ThrowingValue, 4> c;
    c.emplace_back(1);
    c.emplace_back(2);
    ThrowingValue value(9);

    ThrowingValue::throw_after = 1;
    try {
      c.resize(4, value);
      assert(false);
    } catch (int) {
      assert(c.size() == 2);
      ThrowingValue::reset();
      assert_inplace_vector_equal(c, {ThrowingValue(1), ThrowingValue(2)});
    }

    ThrowingValue::reset();
    {
      std::inplace_vector<ThrowingValue, 1> c2{};
      ThrowingValue::throw_after = 0;

      try {
        c2.resize(1);
        assert(false);
      } catch (int) {
        assert(c2.size() == 0);
      }
    }
  }

  return 0;
}
