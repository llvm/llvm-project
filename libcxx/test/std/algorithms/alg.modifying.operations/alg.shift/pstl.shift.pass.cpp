//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++20
// UNSUPPORTED: libcpp-has-no-incomplete-pstl

// <algorithm>

// template<class ExecutionPolicy, class ForwardIterator>
//   ForwardIterator shift_left(ExecutionPolicy&&, ForwardIterator first, ForwardIterator last,
//                              typename iterator_traits<ForwardIterator>::difference_type n);
// template<class ExecutionPolicy, class ForwardIterator>
//   ForwardIterator shift_right(ExecutionPolicy&&, ForwardIterator first, ForwardIterator last,
//                               typename iterator_traits<ForwardIterator>::difference_type n);

#include <algorithm>
#include <cassert>
#include <iterator>
#include <type_traits>

#include "MoveOnly.h"
#include "test_execution_policies.h"
#include "test_iterators.h"
#include "type_algorithms.h"

EXECUTION_POLICY_SFINAE_TEST(shift_left);
EXECUTION_POLICY_SFINAE_TEST(shift_right);

static_assert(sfinae_test_shift_left<int, int*, int*, int>);
static_assert(sfinae_test_shift_right<int, int*, int*, int>);

template <class Iter>
struct Test {
  template <class Policy>
  void operator()(Policy&& policy) {
    using T              = std::iter_value_t<Iter>;
    const int original[] = {1, 2, 3, 4, 5};
    for (int size = 0; size <= 5; ++size) {
      for (int n = 0; n <= size + 1; ++n) {
        T left[]   = {1, 2, 3, 4, 5};
        T right[]  = {1, 2, 3, 4, 5};
        auto end   = std::shift_left(policy, Iter(left), Iter(left + size), n);
        auto begin = std::shift_right(policy, Iter(right), Iter(right + size), n);
        static_assert(std::is_same_v<decltype(end), Iter>);
        static_assert(std::is_same_v<decltype(begin), Iter>);

        if (n >= size) {
          assert(end == Iter(left));
          assert(begin == Iter(right + size));
          assert(std::equal(left, left + size, original));
          assert(std::equal(right, right + size, original));
        } else {
          assert(end == Iter(left + size - n));
          assert(begin == Iter(right + n));
          assert(std::equal(left, left + size - n, original + n));
          assert(std::equal(right + n, right + size, original));
        }
      }
    }
  }
};

int main(int, char**) {
  types::for_each(types::forward_iterator_list<int*>{}, TestIteratorWithPolicies<Test>{});
  types::for_each(types::forward_iterator_list<MoveOnly*>{}, TestIteratorWithPolicies<Test>{});
  return 0;
}
