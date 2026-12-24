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

// template<class InputIterator>
//   constexpr inplace_vector(InputIterator first, InputIterator last);

#include <cassert>
#include <inplace_vector>
#include <type_traits>

#include "../common.h"
#include "test_iterators.h"
#include "test_macros.h"

struct ExplicitFromInt {
  int value;
  constexpr explicit ExplicitFromInt(int v) : value(v) {}
};

template <class T, class Iter>
constexpr void test_iterators() {
  {
    int a[] = {1, 2, 3, 4};
    std::inplace_vector<T, 8> c(Iter(a), Iter(a + 4));
    assert_inplace_vector_equal(c, a);
  }
  { // empty range
    int a[] = {1};
    std::inplace_vector<T, 8> c(Iter(a + 0), Iter(a + 0));
    assert(c.empty());
  }
  { // empty range, N == 0
    int a[] = {1};
    std::inplace_vector<T, 0> c(Iter(a + 0), Iter(a + 0));
    assert(c.empty());
  }
  { // fill to capacity exactly
    int a[] = {1, 2, 3, 4};
    std::inplace_vector<T, 4> c(Iter(a), Iter(a + 4));
    assert_inplace_vector_equal(c, a);
  }
  { // N == 1
    int a[] = {1};
    std::inplace_vector<T, 1> c(Iter(a), Iter(a + 1));
    assert_inplace_vector_equal(c, a);
    std::inplace_vector<T, 1> empty(Iter(a + 0), Iter(a + 0));
    assert(empty.empty());
  }
  { // value type of the iterator differs from T
    int a[] = {1, 2, 3};
    std::inplace_vector<long, 4> c(Iter(a), Iter(a + 3));
    assert_inplace_vector_equal(c, {1L, 2L, 3L});
  }
  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    int a[] = {1, 2, 3};
    std::inplace_vector<ExplicitFromInt, 4> c(Iter(a), Iter(a + 3));
    assert(c.size() == 3);
    assert(c[0].value == 1);
    assert(c[1].value == 2);
    assert(c[2].value == 3);
  }
}

template <typename T>
constexpr bool test() {
  test_iterators<T, cpp17_input_iterator<int*> >();
  test_iterators<T, forward_iterator<int*> >();
  test_iterators<T, bidirectional_iterator<int*> >();
  test_iterators<T, random_access_iterator<int*> >();
  test_iterators<T, contiguous_iterator<int*> >();
  test_iterators<T, int*>();
  test_iterators<T, const int*>();

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    int alive = 0;
    {
      std::inplace_vector<AliveTracker, 4> src{AliveTracker(alive, 1), AliveTracker(alive, 2), AliveTracker(alive, 3)};
      std::inplace_vector<AliveTracker, 4> c(src.begin(), src.end());
      assert_inplace_vector_equal(c, {1, 2, 3});
      assert_inplace_vector_equal(src, {1, 2, 3});
      assert(alive == 6);
    }
    assert(alive == 0);
  }

  // The constructor is only viable for iterators; (size_type, value) is chosen for two integers.
  {
    std::inplace_vector<T, 8> c(3, 4);
    assert_inplace_vector_equal(c, {4, 4, 4});
  }

  return true;
}

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  {
    int a[] = {1, 2, 3, 4, 5};
    assert_throws_bad_alloc([&] { std::inplace_vector<int, 4> c(a, a + 5); });
    assert_throws_bad_alloc([&] {
      std::inplace_vector<int, 4> c(cpp17_input_iterator<int*>(a), cpp17_input_iterator<int*>(a + 5));
    });
    assert_throws_bad_alloc([&] {
      std::inplace_vector<int, 4> c(forward_iterator<int*>(a), forward_iterator<int*>(a + 5));
    });
    assert_throws_bad_alloc([&] { std::inplace_vector<int, 1> c(a, a + 2); });
    assert_throws_bad_alloc([&] { std::inplace_vector<int, 0> c(a, a + 1); });
    assert_throws_bad_alloc([&] {
      std::inplace_vector<int, 0> c(cpp17_input_iterator<int*>(a), cpp17_input_iterator<int*>(a + 1));
    });
  }
  { // No element is leaked when the input exceeds the capacity.
    int alive = 0;
    {
      std::inplace_vector<AliveTracker, 4> src{
          AliveTracker(alive, 1), AliveTracker(alive, 2), AliveTracker(alive, 3), AliveTracker(alive, 4)};
      assert_throws_bad_alloc([&] {
        std::inplace_vector<AliveTracker, 3> c(
            cpp17_input_iterator<AliveTracker*>(src.data()), cpp17_input_iterator<AliveTracker*>(src.data() + 4));
      });
      assert(alive == 4);
    }
    assert(alive == 0);
  }
#endif

  return 0;
}
