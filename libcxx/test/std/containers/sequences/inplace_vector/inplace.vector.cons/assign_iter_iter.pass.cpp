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
//   constexpr void assign(InputIterator first, InputIterator last);

#include <cassert>
#include <inplace_vector>

#include "../common.h"
#include "test_iterators.h"
#include "test_macros.h"

template <class T, class Iter>
constexpr void test_iterators() {
  int a[] = {1, 2, 3, 4};
  std::inplace_vector<T, 8> c{9, 8, 7};
  c.assign(Iter(a), Iter(a + 4));
  assert_inplace_vector_equal(c, a);

  int b[] = {5};
  c.assign(Iter(b), Iter(b + 1));
  assert_inplace_vector_equal(c, b);

  c.assign(Iter(b), Iter(b));
  assert(c.empty());

  // assign into an empty inplace_vector, and fill it to capacity
  int full[] = {1, 2, 3, 4, 5, 6, 7, 8};
  c.assign(Iter(full), Iter(full + 8));
  assert_inplace_vector_equal(c, full);

  // value type of the iterator differs from T
  std::inplace_vector<long, 4> l{9, 9, 9, 9};
  l.assign(Iter(a), Iter(a + 2));
  assert_inplace_vector_equal(l, {1L, 2L});

  // N == 1
  std::inplace_vector<T, 1> one;
  one.assign(Iter(a), Iter(a + 1));
  assert_inplace_vector_equal(one, {1});
  one.assign(Iter(b), Iter(b + 1));
  assert_inplace_vector_equal(one, {5});
  one.assign(Iter(b), Iter(b));
  assert(one.empty());

  // N == 0
  std::inplace_vector<T, 0> z;
  z.assign(Iter(a), Iter(a));
  assert(z.empty());
}

template <typename T>
constexpr bool test() {
  test_iterators<T, cpp17_input_iterator<int*> >();
  test_iterators<T, forward_iterator<int*> >();
  test_iterators<T, bidirectional_iterator<int*> >();
  test_iterators<T, random_access_iterator<int*> >();
  test_iterators<T, int*>();

  if (!TEST_IS_CONSTANT_EVALUATED || TEST_INPLACE_VECTOR_NONTRIVIAL_CONSTEXPR) {
    int alive = 0;
    {
      std::inplace_vector<AliveTracker, 4> src{AliveTracker(alive, 1), AliveTracker(alive, 2), AliveTracker(alive, 3)};
      std::inplace_vector<AliveTracker, 4> c{
          AliveTracker(alive, 7), AliveTracker(alive, 8), AliveTracker(alive, 9), AliveTracker(alive, 10)};
      c.assign(src.begin(), src.begin() + 2); // shrink
      assert_inplace_vector_equal(c, {1, 2});
      assert(alive == 5);
      c.assign(cpp17_input_iterator<AliveTracker*>(src.data()),
               cpp17_input_iterator<AliveTracker*>(src.data() + 3)); // grow
      assert_inplace_vector_equal(c, {1, 2, 3});
      assert(alive == 6);
    }
    assert(alive == 0);
  }

  return true;
}

int main(int, char**) {
  test<int>();
  static_assert(test<int>());
  test<Stringy>();
  test<AllocatingType>();

#ifndef TEST_HAS_NO_EXCEPTIONS
  int a[] = {1, 2, 3, 4, 5};
  std::inplace_vector<int, 4> c{9, 8};
  assert_throws_bad_alloc([&] { c.assign(a, a + 5); });
  assert_throws_bad_alloc([&] { c.assign(cpp17_input_iterator<int*>(a), cpp17_input_iterator<int*>(a + 5)); });
  assert_throws_bad_alloc([&] { c.assign(forward_iterator<int*>(a), forward_iterator<int*>(a + 5)); });

  std::inplace_vector<int, 1> one{9};
  assert_throws_bad_alloc([&] { one.assign(a, a + 2); });
  assert_throws_bad_alloc([&] { one.assign(cpp17_input_iterator<int*>(a), cpp17_input_iterator<int*>(a + 2)); });

  std::inplace_vector<int, 0> z;
  assert_throws_bad_alloc([&] { z.assign(a, a + 1); });
  assert_throws_bad_alloc([&] { z.assign(cpp17_input_iterator<int*>(a), cpp17_input_iterator<int*>(a + 1)); });
#endif

  return 0;
}
