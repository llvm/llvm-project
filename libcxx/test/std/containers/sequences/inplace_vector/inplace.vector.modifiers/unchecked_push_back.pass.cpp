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

// constexpr reference unchecked_push_back(const T& x);
// constexpr reference unchecked_push_back(T&& x);

#include <cassert>
#include <concepts>
#include <inplace_vector>
#include <utility>

#include "../common.h"

#include "copy_move_types.h"
#include "MoveOnly.h"
#include "test_macros.h"

constexpr bool test() {
  {
    std::inplace_vector<int, 3> c;
    int value = 1;

    std::same_as<int&> decltype(auto) r1 = c.unchecked_push_back(value);
    assert(&r1 == &c.back());

    std::same_as<int&> decltype(auto) r2 = c.unchecked_push_back(2);
    assert(&r2 == &c.back());

    assert_inplace_vector_equal(c, {1, 2});
  }

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    {
      std::inplace_vector<MoveOnly, 1> c;
      std::same_as<MoveOnly&> decltype(auto) r = c.unchecked_push_back(MoveOnly(1));
      assert(&r == &c.back());
      assert(c[0].get() == 1);
    }

    {
      TracedCopyMove tracer{};
      std::inplace_vector<TracedCopyMove, 4> c;

      std::same_as<TracedCopyMove&> decltype(auto) r = c.unchecked_push_back(tracer);
      assert(r.constCopy == 1);

      std::same_as<TracedCopyMove&> decltype(auto) r2 = c.unchecked_push_back(r);
      assert(r2.constCopy == 2);

      // T&& overload
      std::same_as<TracedCopyMove&> decltype(auto) r3 = c.unchecked_push_back(std::move(tracer));
      assert(r3.nonConstMove == 1);

      std::same_as<TracedCopyMove&> decltype(auto) r4 = c.unchecked_push_back(std::move(r3));
      assert(r4.nonConstMove == 2);
    }
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

#ifndef TEST_HAS_NO_EXCEPTIONS
  ThrowingValue::reset();
  {
    std::inplace_vector<ThrowingValue, 4> c{ThrowingValue(1)};

    ThrowingValue::throw_after = 0;
    try {
      (void)c.unchecked_push_back(ThrowingValue(2));
      assert(false);
    } catch (int) {
      ThrowingValue::throw_after = -1;
      assert_inplace_vector_equal(c, {ThrowingValue(1)});
    }

    try {
      ThrowingValue val(2);
      ThrowingValue::throw_after = 0;
      (void)c.unchecked_push_back(std::move(val));
      assert(false);
    } catch (int) {
      ThrowingValue::throw_after = -1;
      assert_inplace_vector_equal(c, {ThrowingValue(1)});
    }
  }

  assert(ThrowingValue::alive == 0);
  ThrowingValue::reset();
#endif

  return 0;
}
