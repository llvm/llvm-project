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

// template<class T, size_t N, class Predicate>
//   constexpr typename inplace_vector<T, N>::size_type
//     erase_if(inplace_vector<T, N>& c, Predicate pred);

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "test_macros.h"

constexpr bool test() {
  { // several matches, in the middle and at the end
    std::inplace_vector<int, 8> c{1, 2, 3, 4, 5, 6};
    ASSERT_SAME_TYPE(
        std::inplace_vector<int, 8>::size_type, decltype(std::erase_if(c, [](int v) { return v % 2 == 0; })));
    auto erased = std::erase_if(c, [](int v) { return v % 2 == 0; });
    assert(erased == 3);
    assert_inplace_vector_equal(c, {1, 3, 5});
  }

  auto is_negative = [](int v) { return v < 0; };
  { // none match
    std::inplace_vector<int, 5> c{1, 2, 3, 4, 5};
    assert(std::erase_if(c, is_negative) == 0);
    assert_inplace_vector_equal(c, {1, 2, 3, 4, 5});
  }
  { // all match
    std::inplace_vector<int, 5> c{-1, -2, -3, -4, -5};
    assert(std::erase_if(c, is_negative) == 5);
    assert(c.empty());
  }
  { // first
    std::inplace_vector<int, 5> c{-1, 2, 3, 4, 5};
    assert(std::erase_if(c, is_negative) == 1);
    assert_inplace_vector_equal(c, {2, 3, 4, 5});
  }
  { // adjacent matches
    std::inplace_vector<int, 5> c{1, -2, -3, 4, 5};
    assert(std::erase_if(c, is_negative) == 2);
    assert_inplace_vector_equal(c, {1, 4, 5});
  }
  { // empty
    std::inplace_vector<int, 5> c;
    assert(std::erase_if(c, is_negative) == 0);
    assert(c.empty());
  }

  { // the predicate is called exactly once per element
    std::inplace_vector<int, 8> c{1, 2, 3, 4, 5};
    int calls = 0;
    std::erase_if(c, [&](int v) {
      ++calls;
      return v == 3;
    });
    assert(calls == 5);
    assert_inplace_vector_equal(c, {1, 2, 4, 5});
  }
  { // N == 0
    std::inplace_vector<int, 0> c;
    ASSERT_SAME_TYPE(std::inplace_vector<int, 0>::size_type, decltype(std::erase_if(c, [](int) { return true; })));
    assert(std::erase_if(c, [](int) { return true; }) == 0);
    assert(c.empty());
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
void test_exceptions() {
  for (int k = 0; k != 5; ++k) {
    std::inplace_vector<int, 5> c{0, 1, 0, 2, 0};
    int calls = 0;
    try {
      (void)std::erase_if(c, [&](int v) {
        if (calls++ == k)
          throw 1;
        return v == 0;
      });
      assert(false);
    } catch (int) {
    }
  }

  auto make = [] {
    return std::inplace_vector<ThrowingValue, 5>{
        ThrowingValue(1), ThrowingValue(0), ThrowingValue(2), ThrowingValue(0), ThrowingValue(3)};
  };
  auto is_zero = [](const ThrowingValue& v) { return v == 0; };
  for_each_throw_point(make, [&](auto& c) { (void)std::erase_if(c, is_zero); }, [](auto&, int) {});
}
#endif

int main(int, char**) {
  test();
  static_assert(test());

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_exceptions();
#endif

  return 0;
}
