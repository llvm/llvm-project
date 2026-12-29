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

// template <class ExecutionPolicy,
//           class BidirectionalIterator,
//           class Predicate>
//   BidirectionalIterator stable_partition(ExecutionPolicy&& exec,
//                                          BidirectionalIterator first,
//                                          BidirectionalIterator last,
//                                          Predicate pred);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "MoveOnly.h"
#include "constexpr_random.h"
#include "copy_move_types.h"
#include "runway_sample.h"
#include "test_execution_policies.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "type_algorithms.h"

EXECUTION_POLICY_SFINAE_TEST(stable_partition);

static_assert(sfinae_test_stable_partition<int, int*, int*, bool (*)(int)>);
static_assert(!sfinae_test_stable_partition<std::execution::parallel_policy, int*, int*, bool (*)(int)>);

template <class Iter>
struct TestInt {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto is_odd = [](int i) { return i % 2 == 1; };
    { // Check the return type
      int a[]          = {0};
      decltype(auto) r = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check empty range
      int a[] = {2, 1};
      auto r  = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::begin(a)), is_odd);
      assert(r == Iter(std::begin(a)));
      assert(a[0] == 2);
      assert(a[1] == 1);
    }
    { // Check one true element
      int a[] = {1};
      auto r  = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a)));
      assert(a[0] == 1);
    }
    { // Check one false element
      int a[] = {2};
      auto r  = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a)));
      assert(a[0] == 2);
    }
    { // Check two elements
      int a[] = {2, 1};
      auto r  = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 1);
      assert(a[1] == 2);
    }
    { // Check mixed
      int a[]        = {1, 2, 3, 4, 5, 6, 7, 8, 9};
      int expected[] = {1, 3, 5, 7, 9, 2, 4, 6, 8};
      auto r         = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 5));
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check reversed mixed
      int a[]        = {9, 8, 7, 6, 5, 4, 3, 2, 1};
      int expected[] = {9, 7, 5, 3, 1, 8, 6, 4, 2};
      auto r         = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 5));
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check shuffled inputs of sampled sizes
      int a[1073];
      int expected[std::size(a)];
      support::simple_random_generator randomness;
      runway_sample(std::size(a) + 1, [&](std::size_t n) {
        std::iota(std::begin(a), std::begin(a) + n, 0);
        support::shuffle(std::begin(a), std::begin(a) + n, randomness);
        auto mid = std::copy_if(std::begin(a), std::begin(a) + n, std::begin(expected), is_odd);
        std::remove_copy_if(std::begin(a), std::begin(a) + n, mid, is_odd);
        auto r = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::begin(a) + n), is_odd);
        assert(r == Iter(std::begin(a) + n / 2));
        assert(std::equal(std::begin(a), std::begin(a) + n, std::begin(expected)));
      });
    }
  }
};

template <class Iter>
struct TestStability {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    using P     = std::pair<int, int>; // (key, original position)
    auto is_odd = [](const P& p) { return p.first % 2 == 1; };
    { // Check mixed
      P a[]        = {P(0, 1), P(0, 2), P(1, 1), P(1, 2), P(2, 1), P(2, 2), P(3, 1), P(3, 2), P(4, 1), P(4, 2)};
      P expected[] = {P(1, 1), P(1, 2), P(3, 1), P(3, 2), P(0, 1), P(0, 2), P(2, 1), P(2, 2), P(4, 1), P(4, 2)};
      auto r       = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 4));
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check all false
      P a[]        = {P(0, 1), P(0, 2), P(2, 1), P(2, 2), P(4, 1), P(4, 2), P(6, 1), P(6, 2), P(8, 1), P(8, 2)};
      P expected[] = {P(0, 1), P(0, 2), P(2, 1), P(2, 2), P(4, 1), P(4, 2), P(6, 1), P(6, 2), P(8, 1), P(8, 2)};
      auto r       = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a)));
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check all true
      P a[]        = {P(1, 1), P(1, 2), P(3, 1), P(3, 2), P(5, 1), P(5, 2), P(7, 1), P(7, 2), P(9, 1), P(9, 2)};
      P expected[] = {P(1, 1), P(1, 2), P(3, 1), P(3, 2), P(5, 1), P(5, 2), P(7, 1), P(7, 2), P(9, 1), P(9, 2)};
      auto r       = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a)));
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check all false but first true
      P a[]        = {P(1, 1), P(0, 2), P(2, 1), P(2, 2), P(4, 1), P(4, 2), P(6, 1), P(6, 2), P(8, 1), P(8, 2)};
      P expected[] = {P(1, 1), P(0, 2), P(2, 1), P(2, 2), P(4, 1), P(4, 2), P(6, 1), P(6, 2), P(8, 1), P(8, 2)};
      auto r       = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check all false but last true
      P a[]        = {P(0, 1), P(0, 2), P(2, 1), P(2, 2), P(4, 1), P(4, 2), P(6, 1), P(6, 2), P(8, 1), P(1, 2)};
      P expected[] = {P(1, 2), P(0, 1), P(0, 2), P(2, 1), P(2, 2), P(4, 1), P(4, 2), P(6, 1), P(6, 2), P(8, 1)};
      auto r       = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check all true but first false
      P a[]        = {P(0, 1), P(1, 2), P(3, 1), P(3, 2), P(5, 1), P(5, 2), P(7, 1), P(7, 2), P(9, 1), P(9, 2)};
      P expected[] = {P(1, 2), P(3, 1), P(3, 2), P(5, 1), P(5, 2), P(7, 1), P(7, 2), P(9, 1), P(9, 2), P(0, 1)};
      auto r       = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a) - 1));
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check all true but last false
      P a[]        = {P(1, 1), P(1, 2), P(3, 1), P(3, 2), P(5, 1), P(5, 2), P(7, 1), P(7, 2), P(9, 1), P(0, 2)};
      P expected[] = {P(1, 1), P(1, 2), P(3, 1), P(3, 2), P(5, 1), P(5, 2), P(7, 1), P(7, 2), P(9, 1), P(0, 2)};
      auto r       = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a) - 1));
      assert(std::equal(std::begin(a), std::end(a), std::begin(expected)));
    }
    { // Check shuffled inputs of sampled sizes with many equivalent elements
      P a[1073];
      support::simple_random_generator randomness;
      runway_sample(std::size(a) + 1, [&](std::size_t n) {
        for (std::size_t i = 0; i < n; ++i)
          a[i].first = static_cast<int>(i / 3); // 0, 0, 0, 1, 1, 1, ...
        support::shuffle(std::begin(a), std::begin(a) + n, randomness);
        for (std::size_t i = 0; i < n; ++i)
          a[i].second = static_cast<int>(i); // 0, 1, 2, 3, ...
        auto r   = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::begin(a) + n), is_odd);
        auto mid = std::begin(a) + std::count_if(std::begin(a), std::begin(a) + n, is_odd);
        assert(r == Iter(mid));
        assert(std::all_of(std::begin(a), mid, is_odd));
        assert(std::none_of(mid, std::begin(a) + n, is_odd));
        // Verify that the original positions are increasing within each part.
        auto by_order = [](const P& x, const P& y) { return x.second < y.second; };
        assert(std::is_sorted(std::begin(a), mid, by_order));
        assert(std::is_sorted(mid, std::begin(a) + n, by_order));
      });
    }
  }
};

template <class Iter>
struct TestMoveOnly {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto is_odd    = [](const MoveOnly& x) { return x.get() % 2 == 1; };
    MoveOnly a[]   = {3, 6, 0, 4, 1, 2, 5};
    int expected[] = {3, 1, 5, 6, 0, 4, 2};
    auto r         = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
    assert(r == Iter(std::begin(a) + 3));
    for (std::size_t i = 0; i != std::size(a); ++i)
      assert(a[i].get() == expected[i]);
  }
};

template <class Iter>
struct TestNonDefaultConstructible {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    using NDC      = NonDefaultConstructible;
    auto is_odd    = [](const NDC& x) { return x.get() % 2 == 1; };
    NDC a[]        = {NDC(3), NDC(6), NDC(0), NDC(4), NDC(1), NDC(2), NDC(5)};
    int expected[] = {3, 1, 5, 6, 0, 4, 2};
    auto r         = std::stable_partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
    assert(r == Iter(std::begin(a) + 3));
    for (std::size_t i = 0; i != std::size(a); ++i)
      assert(a[i].get() == expected[i]);
  }
};

template <class Iter>
struct TestString {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto is_odd = [](const std::string& s) { return (s.back() - '0') % 2 == 1; };
    support::simple_random_generator randomness;
    for (std::size_t size : {0, 1, 2, 3, 10, 100}) {
      std::vector<std::string> a(size);
      for (std::size_t i = 0; i < size; ++i) {
        std::string num = std::to_string(i);
        a[i]            = std::string(32 - num.size(), '0') + num;
      }
      support::shuffle(a.begin(), a.end(), randomness);
      std::vector<std::string> expected;
      std::copy_if(a.begin(), a.end(), std::back_inserter(expected), is_odd);
      std::remove_copy_if(a.begin(), a.end(), std::back_inserter(expected), is_odd);
      auto r = std::stable_partition(policy, Iter(a.data()), Iter(a.data() + size), is_odd);
      assert(r == Iter(a.data() + size / 2));
      assert(a == expected);
    }
  }
};

int main(int, char**) {
  types::for_each(types::bidirectional_iterator_list<int*>{}, TestIteratorWithPolicies<TestInt>{});
  types::for_each(
      types::bidirectional_iterator_list<std::pair<int, int>*>{}, TestIteratorWithPolicies<TestStability>{});
  types::for_each(types::bidirectional_iterator_list<MoveOnly*>{}, TestIteratorWithPolicies<TestMoveOnly>{});
  types::for_each(types::bidirectional_iterator_list<NonDefaultConstructible*>{},
                  TestIteratorWithPolicies<TestNonDefaultConstructible>{});
  types::for_each(types::bidirectional_iterator_list<std::string*>{}, TestIteratorWithPolicies<TestString>{});
  return 0;
}
