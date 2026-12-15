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
//   void sort(ExecutionPolicy&& exec,
//             RandomAccessIterator first, RandomAccessIterator last,
//             Compare comp);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <iterator>
#include <string>
#include <type_traits>
#include <vector>

#include "MoveOnly.h"
#include "NonDefaultConstructible.h"
#include "constexpr_random.h"
#include "runway_sample.h"
#include "test_execution_policies.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "type_algorithms.h"

EXECUTION_POLICY_SFINAE_TEST(sort);

static_assert(sfinae_test_sort<int, int*, int*, bool (*)(int, int)>);
static_assert(!sfinae_test_sort<std::execution::parallel_policy, int*, int*, bool (*)(int, int)>);

template <class Iter>
struct TestInt {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto comp = std::greater<>{};
    { // Check the return type
      int a[] = {1};
      static_assert(std::is_same_v<decltype(std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp)), void>);
    }
    { // Check empty range
      int a[]        = {1, 2, 3, 2, 6, 4};
      int expected[] = {1, 2, 3, 2, 6, 4};
      std::sort(policy, Iter(std::begin(a)), Iter(std::begin(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check one element
      int a[]        = {1};
      int expected[] = {1};
      std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check two elements
      int a[]        = {1, 2};
      int expected[] = {2, 1};
      std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check three elements
      int a[]        = {2, 1, 4};
      int expected[] = {4, 2, 1};
      std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check some elements
      int a[]        = {1, 2, 3, 2, 6, 4};
      int expected[] = {6, 4, 3, 2, 2, 1};
      std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check a longer range
      int a[]        = {2, 1, 4, 4, 7, 2, 4, 1, 6};
      int expected[] = {7, 6, 4, 4, 4, 2, 2, 1, 1};
      std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check already sorted
      int a[]        = {7, 6, 4, 4, 4, 2, 2, 1, 1};
      int expected[] = {7, 6, 4, 4, 4, 2, 2, 1, 1};
      std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check reversed
      int a[]        = {1, 1, 2, 2, 4, 4, 4, 6, 7};
      int expected[] = {7, 6, 4, 4, 4, 2, 2, 1, 1};
      std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check a repeating pattern
      int a[]        = {1, 2, 3, 1, 2, 3, 1, 2, 3};
      int expected[] = {3, 3, 3, 2, 2, 2, 1, 1, 1};
      std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check all equal
      int a[] = {7, 7, 7, 7, 7};
      std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(std::all_of(std::begin(a), std::end(a), [](int x) { return x == 7; }));
    }
    { // Check all permutations of five elements
      int sorted[] = {4, 3, 2, 1, 0};
      int p[]      = {4, 3, 2, 1, 0};
      do {
        int a[std::size(p)];
        std::copy(std::begin(p), std::end(p), std::begin(a));
        std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
        assert(std::equal(std::begin(a), std::end(a), std::begin(sorted)));
      } while (std::next_permutation(std::begin(p), std::end(p), comp));
    }
    { // Check shuffled inputs of sampled sizes
      int sorted[1073];
      std::generate(std::rbegin(sorted), std::rend(sorted), [v = 0]() mutable { return v++ / 2; });
      support::simple_random_generator randomness;
      runway_sample(std::size(sorted) + 1, [&](std::size_t n) {
        int a[std::size(sorted)];
        std::copy(std::begin(sorted), std::begin(sorted) + n, std::begin(a));
        support::shuffle(std::begin(a), std::begin(a) + n, randomness);
        std::sort(policy, Iter(std::begin(a)), Iter(std::begin(a) + n), comp);
        assert(std::equal(std::begin(a), std::begin(a) + n, std::begin(sorted)));
      });
    }
  }
};

template <class Iter>
struct TestMoveOnly {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    MoveOnly a[] = {3, 5, 0, 4, 1, 2};
    std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), std::greater<>{});
    for (std::size_t i = 0; i != std::size(a); ++i)
      assert(a[i].get() == static_cast<int>(std::size(a) - 1 - i));
  }
};

template <class Iter>
struct TestNonDefaultConstructible {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    using NDC = NonDefaultConstructible;
    NDC a[]   = {NDC(3), NDC(5), NDC(0), NDC(4), NDC(1), NDC(2)};
    std::sort(policy, Iter(std::begin(a)), Iter(std::end(a)), [](const NDC& l, const NDC& r) {
      return l.get() > r.get();
    });
    for (std::size_t i = 0; i != std::size(a); ++i)
      assert(a[i].get() == static_cast<int>(std::size(a) - 1 - i));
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
      std::vector<std::string> a = sorted;
      support::shuffle(a.begin(), a.end(), randomness);
      std::sort(policy, Iter(a.data()), Iter(a.data() + size), comp);
      assert(a == sorted);
    }
  }
};

int main(int, char**) {
  types::for_each(types::random_access_iterator_list<int*>{}, TestIteratorWithPolicies<TestInt>{});
  types::for_each(types::random_access_iterator_list<MoveOnly*>{}, TestIteratorWithPolicies<TestMoveOnly>{});
  types::for_each(types::random_access_iterator_list<NonDefaultConstructible*>{},
                  TestIteratorWithPolicies<TestNonDefaultConstructible>{});
  types::for_each(types::random_access_iterator_list<std::string*>{}, TestIteratorWithPolicies<TestString>{});
  return 0;
}
