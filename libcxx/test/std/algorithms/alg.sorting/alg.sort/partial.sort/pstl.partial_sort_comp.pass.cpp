//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <algorithm>

// REQUIRES: std-at-least-c++17

// UNSUPPORTED: libcpp-has-no-incomplete-pstl

// template<class ExecutionPolicy, class RandomAccessIterator, class Compare>
//   void partial_sort(ExecutionPolicy&& exec,
//                     RandomAccessIterator first,
//                     RandomAccessIterator middle,
//                     RandomAccessIterator last,
//                     Compare comp);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <iterator>
#include <numeric>
#include <type_traits>
#include <random>

#include "test_execution_policies.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "type_algorithms.h"
#include "MoveOnly.h"

EXECUTION_POLICY_SFINAE_TEST(partial_sort);

static_assert(sfinae_test_partial_sort<int, int*, int*, int*, bool (*)(int, int)>);
static_assert(!sfinae_test_partial_sort<std::execution::parallel_policy, int*, int*, int*, bool (*)(int, int)>);

// Checks the postconditions of partial_sort with std::greater: [first, middle) is sorted, no element in
// [middle, last) is greater than an element in [first, middle), and [first, last) is a permutation of the
// original sequence.
template <class T>
void check_partially_sorted(const int* orig, const T* first, const T* middle, const T* last) {
  auto comp = std::greater{};
  assert(std::is_sorted(first, middle, comp));
  assert(std::is_permutation(first, last, orig));
  assert(first == middle || std::all_of(middle, last, [&](const T& x) { return !comp(x, *(middle - 1)); }));
}

template <class Iter>
struct TestInt {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto comp = std::greater{};
    { // Check the return type
      int a[] = {1};
      static_assert(std::is_same_v<decltype(std::partial_sort(
                                       policy, Iter(std::begin(a)), Iter(std::begin(a)), Iter(std::end(a)), comp)),
                                   void>);
    }
    { // Check empty range
      int orig[] = {1, 2, 3};
      int a[std::size(orig)];
      std::copy(std::begin(orig), std::end(orig), std::begin(a));
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::begin(a)), Iter(std::begin(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(orig)));
    }
    { // Check empty sorted part
      int orig[] = {1, 2, 3};
      int a[std::size(orig)];
      std::copy(std::begin(orig), std::end(orig), std::begin(a));
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::begin(a)), Iter(std::end(a)), comp);
      check_partially_sorted(std::begin(orig), std::begin(a), std::begin(a), std::end(a));
    }
    { // Check one element
      int orig[] = {1};
      int a[std::size(orig)];
      std::copy(std::begin(orig), std::end(orig), std::begin(a));
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::end(a)), Iter(std::end(a)), comp);
      check_partially_sorted(std::begin(orig), std::begin(a), std::end(a), std::end(a));
    }
    { // Check the first element only
      int orig[] = {1, 3, 2, 5, 4};
      int a[std::size(orig)];
      std::copy(std::begin(orig), std::end(orig), std::begin(a));
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::begin(a) + 1), Iter(std::end(a)), comp);
      check_partially_sorted(std::begin(orig), std::begin(a), std::begin(a) + 1, std::end(a));
    }
    { // Check some elements
      int orig[] = {2, 1, 4, 4, 7, 2, 4, 1, 6};
      int a[std::size(orig)];
      std::copy(std::begin(orig), std::end(orig), std::begin(a));
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::begin(a) + 4), Iter(std::end(a)), comp);
      check_partially_sorted(std::begin(orig), std::begin(a), std::begin(a) + 4, std::end(a));
    }
    { // Check all elements
      int orig[] = {2, 1, 4, 4, 7, 2, 4, 1, 6};
      int a[std::size(orig)];
      std::copy(std::begin(orig), std::end(orig), std::begin(a));
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::end(a)), Iter(std::end(a)), comp);
      check_partially_sorted(std::begin(orig), std::begin(a), std::end(a), std::end(a));
    }
    { // Check all but the last element
      int orig[] = {2, 1, 4, 4, 7, 2, 4, 1, 6};
      int a[std::size(orig)];
      std::copy(std::begin(orig), std::end(orig), std::begin(a));
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::end(a) - 1), Iter(std::end(a)), comp);
      check_partially_sorted(std::begin(orig), std::begin(a), std::end(a) - 1, std::end(a));
    }
    { // Check already sorted
      int orig[] = {6, 5, 4, 3, 2, 1};
      int a[std::size(orig)];
      std::copy(std::begin(orig), std::end(orig), std::begin(a));
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::begin(a) + 3), Iter(std::end(a)), comp);
      check_partially_sorted(std::begin(orig), std::begin(a), std::begin(a) + 3, std::end(a));
    }
    { // Check reversed
      int orig[] = {1, 2, 3, 4, 5, 6};
      int a[std::size(orig)];
      std::copy(std::begin(orig), std::end(orig), std::begin(a));
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::begin(a) + 3), Iter(std::end(a)), comp);
      check_partially_sorted(std::begin(orig), std::begin(a), std::begin(a) + 3, std::end(a));
    }
    { // Check all combinations of middle and last
      int orig[] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9};
      int a[std::size(orig)];
      for (std::size_t n = 0; n <= std::size(orig); ++n) {
        for (std::size_t m = 0; m <= n; ++m) {
          std::copy(std::begin(orig), std::begin(orig) + n, std::begin(a));
          std::partial_sort(policy, Iter(std::begin(a)), Iter(std::begin(a) + m), Iter(std::begin(a) + n), comp);
          check_partially_sorted(std::begin(orig), std::begin(a), std::begin(a) + m, std::begin(a) + n);
        }
      }
    }
    { // Check large inputs and middles (combinatorially)
#ifndef TEST_HAS_NO_RANDOM_DEVICE
      int orig[1000];
      int a[std::size(orig)];
      std::mt19937_64 rnd{std::random_device{}()};
      for (std::size_t n : {0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 100, 500, 1000}) {
        for (std::size_t m : {0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 100, 500, 1000}) {
          if (m > n)
            continue;
          std::iota(std::begin(orig), std::begin(orig) + n, 0);
          std::shuffle(std::begin(orig), std::begin(orig) + n, rnd);
          std::copy(std::begin(orig), std::begin(orig) + n, std::begin(a));

          std::partial_sort(policy, Iter(std::begin(a)), Iter(std::begin(a) + m), Iter(std::begin(a) + n), comp);
          check_partially_sorted(std::begin(orig), std::begin(a), std::begin(a) + m, std::begin(a) + n);
        }
      }
#endif
    }
  }
};

template <class Iter>
struct TestMoveOnly {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto comp = std::greater{};
    { // Check the return type
      MoveOnly a[] = {1};
      static_assert(std::is_same_v<decltype(std::partial_sort(
                                       policy, Iter(std::begin(a)), Iter(std::begin(a)), Iter(std::end(a)), comp)),
                                   void>);
    }
    { // Check that sorting MoveOnly elements is supported
      int orig[]   = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9};
      MoveOnly a[] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9};
      std::partial_sort(policy, Iter(std::begin(a)), Iter(std::begin(a) + 5), Iter(std::end(a)), comp);
      check_partially_sorted(orig, std::begin(a), std::begin(a) + 5, std::end(a));
    }
  }
};

int main(int, char**) {
  types::for_each(types::random_access_iterator_list<int*>{}, TestIteratorWithPolicies<TestInt>{});
  types::for_each(types::random_access_iterator_list<MoveOnly*>{}, TestIteratorWithPolicies<TestMoveOnly>{});
  return 0;
}
