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

// template<class T, size_t N, class U = T>
//   constexpr typename inplace_vector<T, N>::size_type
//     erase(inplace_vector<T, N>& c, const U& value);

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "test_macros.h"

struct Comparable {
  int value;
  constexpr bool operator==(const Comparable& other) const { return value == other.value; }
  constexpr bool operator==(int i) const { return value == i; }
};

template <typename T>
constexpr bool test() {
  { // several matches, in the middle and at the end
    std::inplace_vector<T, 8> c{1, 2, 3, 2, 4, 2};
    ASSERT_SAME_TYPE(typename std::inplace_vector<T, 8>::size_type, decltype(std::erase(c, 2)));
    auto erased = std::erase(c, 2);
    assert(erased == 3);
    assert_inplace_vector_equal(c, {1, 3, 4});
  }

  { // none match
    std::inplace_vector<T, 5> c{1, 2, 3, 4, 5};
    assert(std::erase(c, 0) == 0);
    assert_inplace_vector_equal(c, {1, 2, 3, 4, 5});
  }
  { // all match
    std::inplace_vector<T, 5> c{0, 0, 0, 0, 0};
    assert(std::erase(c, 0) == 5);
    assert(c.empty());
  }
  { // first
    std::inplace_vector<T, 5> c{0, 2, 3, 4, 5};
    assert(std::erase(c, 0) == 1);
    assert_inplace_vector_equal(c, {2, 3, 4, 5});
  }
  { // adjacent matches
    std::inplace_vector<T, 5> c{1, 0, 0, 4, 5};
    assert(std::erase(c, 0) == 2);
    assert_inplace_vector_equal(c, {1, 4, 5});
  }
  { // empty
    std::inplace_vector<T, 5> c;
    assert(std::erase(c, 0) == 0);
    assert(c.empty());
  }

  { // U defaults to T, so a braced-init-list can be used for the value
    std::inplace_vector<Comparable, 4> c{{1}, {2}, {1}};
    auto erased = std::erase(c, {1});
    assert(erased == 2);
    assert(c.size() == 1 && c[0].value == 2);
  }
  { // U may differ from T
    std::inplace_vector<Comparable, 4> c{{1}, {2}, {1}};
    auto erased = std::erase(c, 2);
    assert(erased == 1);
    assert(c.size() == 2 && c[0].value == 1 && c[1].value == 1);
  }
  { // N == 1
    std::inplace_vector<T, 1> c;
    assert(std::erase(c, 1) == 0);
    assert(c.empty());
    c.push_back(1);
    assert(std::erase(c, 0) == 0);
    assert_inplace_vector_equal(c, {1});
    assert(std::erase(c, 1) == 1);
    assert(c.empty());
  }
  { // N == 2
    std::inplace_vector<T, 2> c{1, 2};
    assert(std::erase(c, 1) == 1);
    assert_inplace_vector_equal(c, {2});
    c = {1, 2};
    assert(std::erase(c, 2) == 1);
    assert_inplace_vector_equal(c, {1});
    c = {1, 1};
    assert(std::erase(c, 1) == 2);
    assert(c.empty());
  }
  { // N == 0
    std::inplace_vector<T, 0> c;
    ASSERT_SAME_TYPE(typename std::inplace_vector<T, 0>::size_type, decltype(std::erase(c, 1)));
    assert(std::erase(c, 1) == 0);
    assert(c.empty());
  }

  return true;
}

#ifndef TEST_HAS_NO_EXCEPTIONS
struct ThrowingEq {
  static inline int comparisons = 0;
  static inline int throw_on    = -1;
  int value;

  friend bool operator==(const ThrowingEq& x, int i) {
    if (comparisons++ == throw_on)
      throw 1;
    return x.value == i;
  }
};

void test_exceptions() {
  // remove compares every element with value, so an exception thrown by any of these comparisons
  // propagates.
  for (int k = 0; k != 5; ++k) {
    std::inplace_vector<ThrowingEq, 5> c{{0}, {1}, {0}, {2}, {0}};
    ThrowingEq::comparisons = 0;
    ThrowingEq::throw_on    = k;
    try {
      (void)std::erase(c, 0);
      assert(false);
    } catch (int) {
    }
    ThrowingEq::throw_on = -1;
  }

  auto make = [] {
    return std::inplace_vector<ThrowingValue, 5>{
        ThrowingValue(1), ThrowingValue(0), ThrowingValue(2), ThrowingValue(0), ThrowingValue(3)};
  };
  for_each_throw_point(make, [](auto& c) { (void)std::erase(c, ThrowingValue(0)); }, [](auto&, int) {});
}
#endif

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  test_exceptions();
#endif

  return 0;
}
