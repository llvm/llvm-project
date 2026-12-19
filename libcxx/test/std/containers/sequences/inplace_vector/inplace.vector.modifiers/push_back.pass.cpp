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

// constexpr reference push_back(const T& x);
// constexpr reference push_back(T&& x);

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "MoveOnly.h"
#include "test_macros.h"

#ifndef TEST_HAS_NO_EXCEPTIONS
struct ThrowingCopy {
  int value_;
  static inline bool throw_now = false;

  ThrowingCopy(int value) : value_(value) {}
  ThrowingCopy(const ThrowingCopy& other) : value_(other.value_) {
    if (throw_now)
      throw 1;
  }

  ThrowingCopy& operator=(const ThrowingCopy&) = default;

  bool operator==(const ThrowingCopy&) const = default;
};

struct ThrowingMove {
  int value_;
  ThrowingMove(int value) : value_(value) {}

  ThrowingMove(const ThrowingMove&) = default;
  ThrowingMove(const ThrowingMove&& other) : value_(other.value_) {
    if (throw_now)
      throw 1;
  }

  static inline bool throw_now = false;

  bool operator==(const ThrowingMove&) const = default;
};
#endif

constexpr bool test() {
  int x = 1;
  {
    std::inplace_vector<int, 3> c;
    ASSERT_SAME_TYPE(int&, decltype(c.push_back(x)));
    int& r1 = c.push_back(x);
    assert(&r1 == &c.back());
    assert(c.back() == 1);

    x       = 2;
    int& r2 = c.push_back(x);
    assert(&r2 == &c.back());
    assert_inplace_vector_equal(c, {1, 2});
  }

  {
    std::inplace_vector<int, 3> c;
    ASSERT_SAME_TYPE(int&, decltype(c.push_back(1)));
    int& r = c.push_back(1);
    assert(&r == &c.back());
    assert(c.back() == 1);
    c.push_back(2);
    assert_inplace_vector_equal(c, {1, 2});
  }

  // T&&
  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    std::inplace_vector<MoveOnly, 3> c;
    MoveOnly m(1);
    MoveOnly& r = c.push_back(std::move(m));
    assert(&r == &c.back());
    assert(c.back().get() == 1);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

#ifndef TEST_HAS_NO_EXCEPTIONS
  {
    std::inplace_vector<int, 2> c{1, 2};
    int x = 3;
    assert_throws_bad_alloc([&] { c.push_back(x); });
    assert_inplace_vector_equal(c, {1, 2});
  }
  {
    std::inplace_vector<int, 2> c{1, 2};
    assert_throws_bad_alloc([&] { c.push_back(3); });
    assert_inplace_vector_equal(c, {1, 2});
  }
  {
    std::inplace_vector<ThrowingCopy, 4> c{1, 2, 3};
    ThrowingCopy value(2);
    ThrowingCopy::throw_now = true;
    try {
      c.push_back(value);
      assert(false);
    } catch (int) {
      ThrowingCopy::throw_now = false;
      assert_inplace_vector_equal(c, {1, 2, 3});
    }
  }
  {
    std::inplace_vector<ThrowingMove, 4> c{1, 2, 3};
    try {
      ThrowingMove item(4);
      ThrowingMove::throw_now = true;
      c.push_back(std::move(item));
      assert(false);
    } catch (int) {
      ThrowingMove::throw_now = false;
      assert_inplace_vector_equal(c, {1, 2, 3});
    }
  }
#endif

  return 0;
}
