//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++17

// UNSUPPORTED: libcpp-has-no-incomplete-pstl

// <algorithm>

// template<class ExecutionPolicy, class RandomAccessIterator, class Compare>
//   void
//   nth_element(ExecutionPolicy&& exec,
//               RandomAccessIterator first,
//               RandomAccessIterator nth,
//               RandomAccessIterator last,
//               Compare comp);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <iterator>
#include <string>
#include <type_traits>
#include <vector>

#include "MoveOnly.h"
#include "constexpr_random.h"
#include "runway_sample.h"
#include "test_execution_policies.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "type_algorithms.h"

EXECUTION_POLICY_SFINAE_TEST(nth_element);

static_assert(sfinae_test_nth_element<int, int*, int*, int*, bool (*)(int, int)>);
static_assert(!sfinae_test_nth_element<std::execution::parallel_policy, int*, int*, int*, bool (*)(int, int)>);

// Checks that:
// - [first, last) is a permutation of [sorted, sorted + (last - first)), which is sorted w.r.t. `comp`
// - *nth is equal to the element at the same position in the sorted range
// - [first, nth) and [nth, last) are partitioned around *nth w.r.t. `comp`.
template <class T, class Comp>
void check_nth_element(const T* first, const T* nth, const T* last, const T* sorted, Comp comp) {
  std::vector<T> v(first, last);
  std::sort(v.begin(), v.end(), comp);
  assert(std::equal(v.begin(), v.end(), sorted));
  if (nth == last)
    return;
  assert(*nth == sorted[nth - first]);
  assert(std::none_of(first, nth, [&](const T& x) { return comp(*nth, x); }));
  assert(std::none_of(nth + 1, last, [&](const T& x) { return comp(x, *nth); }));
}

template <class Iter>
struct TestInt {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto comp = std::greater<>{};
    { // Check the return type
      int a[] = {0};
      static_assert(std::is_same_v<decltype(std::nth_element(
                                       policy, Iter(std::begin(a)), Iter(std::begin(a)), Iter(std::end(a)), comp)),
                                   void>);
    }
    { // Check empty
      int a[] = {1};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a)), Iter(std::begin(a)), comp);
      assert(a[0] == 1);
    }
    { // Check one element, nth at first
      int a[] = {1};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(a[0] == 1);
    }
    { // Check one element, nth at last
      int a[] = {1};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::end(a)), Iter(std::end(a)), comp);
      assert(a[0] == 1);
    }
    { // Check two sorted elements, nth at first
      int a[] = {1, 0};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(a[0] == 1);
      assert(a[1] == 0);
    }
    { // Check two sorted elements, nth at second
      int a[] = {1, 0};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a) + 1), Iter(std::end(a)), comp);
      assert(a[0] == 1);
      assert(a[1] == 0);
    }
    { // Check two reversed elements, nth at first
      int a[] = {0, 1};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(a[0] == 1);
      assert(a[1] == 0);
    }
    { // Check two reversed elements, nth at second
      int a[] = {0, 1};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a) + 1), Iter(std::end(a)), comp);
      assert(a[0] == 1);
      assert(a[1] == 0);
    }
    { // Check two reversed elements, nth at last, the elements are only permuted
      int a[]      = {0, 1};
      int sorted[] = {1, 0};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::end(a)), Iter(std::end(a)), comp);
      check_nth_element(std::begin(a), std::end(a), std::end(a), std::begin(sorted), comp);
    }
    { // Check all equal
      int a[] = {7, 7, 7, 7, 7};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a) + 2), Iter(std::end(a)), comp);
      assert(std::all_of(std::begin(a), std::end(a), [](int x) { return x == 7; }));
    }
    { // Check all permutations of five elements, nth at every position
      int sorted[] = {4, 3, 2, 1, 0};
      int p[]      = {4, 3, 2, 1, 0};
      do {
        for (std::size_t nth = 0; nth <= std::size(p); ++nth) {
          int a[std::size(p)];
          std::copy(std::begin(p), std::end(p), std::begin(a));
          std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a) + nth), Iter(std::end(a)), comp);
          check_nth_element(std::begin(a), std::begin(a) + nth, std::end(a), std::begin(sorted), comp);
        }
      } while (std::next_permutation(std::begin(p), std::end(p), comp));
    }
    { // Check at sampled positions
      int sorted[1073];
      std::generate(std::rbegin(sorted), std::rend(sorted), [v = 0]() mutable { return v++ / 2; });
      support::simple_random_generator randomness;
      runway_sample(std::size(sorted) + 1, [&](std::size_t n) {
        int a[std::size(sorted)];
        std::copy(std::begin(sorted), std::begin(sorted) + n, std::begin(a));
        support::shuffle(std::begin(a), std::begin(a) + n, randomness);
        size_t nth = n / 2;
        std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a) + nth), Iter(std::begin(a) + n), comp);
        check_nth_element(std::begin(a), std::begin(a) + nth, std::begin(a) + n, sorted, comp);
      });
    }
  }
};

template <class Iter>
struct TestMoveOnly {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto comp = std::greater<>{};
    for (std::size_t nth = 0; nth != 6; ++nth) {
      MoveOnly a[] = {3, 5, 0, 4, 1, 2};
      std::nth_element(policy, Iter(std::begin(a)), Iter(std::begin(a) + nth), Iter(std::end(a)), comp);
      assert(a[nth].get() == static_cast<int>(5 - nth));
      assert(std::all_of(std::begin(a), std::begin(a) + nth, [&](const MoveOnly& x) { return comp(x, a[nth]); }));
      assert(std::all_of(std::begin(a) + nth + 1, std::end(a), [&](const MoveOnly& x) { return comp(a[nth], x); }));
    }
  }
};

template <class Iter>
struct TestString {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto comp = std::greater<>{};
    support::simple_random_generator randomness;
    for (std::size_t size : {0, 1, 2, 3, 10, 100}) {
      std::vector<std::string> sorted(size);
      for (std::size_t i = 0; i < size; ++i) {
        std::string num = std::to_string(size - 1 - i);
        sorted[i]       = std::string(32 - num.size(), '0') + num;
      }
      runway_sample(size + 1, [&](std::size_t nth) {
        std::vector<std::string> a = sorted;
        support::shuffle(a.begin(), a.end(), randomness);
        std::nth_element(policy, Iter(a.data()), Iter(a.data() + nth), Iter(a.data() + size), comp);
        check_nth_element(a.data(), a.data() + nth, a.data() + size, sorted.data(), comp);
      });
    }
  }
};

int main(int, char**) {
  types::for_each(types::random_access_iterator_list<int*>{}, TestIteratorWithPolicies<TestInt>{});
  types::for_each(types::random_access_iterator_list<MoveOnly*>{}, TestIteratorWithPolicies<TestMoveOnly>{});
  types::for_each(types::random_access_iterator_list<std::string*>{}, TestIteratorWithPolicies<TestString>{});
  return 0;
}
