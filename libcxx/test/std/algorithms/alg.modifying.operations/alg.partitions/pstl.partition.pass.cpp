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
//           class ForwardIterator,
//           class Predicate>
//   ForwardIterator partition(ExecutionPolicy&& exec,
//                             ForwardIterator first,
//                             ForwardIterator last,
//                             Predicate pred);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "MoveOnly.h"
#include "constexpr_random.h"
#include "copy_move_types.h"
#include "runway_sample.h"
#include "test_execution_policies.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "type_algorithms.h"

EXECUTION_POLICY_SFINAE_TEST(partition);

static_assert(sfinae_test_partition<int, int*, int*, bool (*)(int)>);
static_assert(!sfinae_test_partition<std::execution::parallel_policy, int*, int*, bool (*)(int)>);

template <class Iter>
struct TestInt {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto is_odd = [](int i) { return i % 2 == 1; };
    { // Check the return type
      int a[]          = {0};
      decltype(auto) r = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check empty range
      int a[] = {1, 2};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::begin(a)), is_odd);
      assert(r == Iter(std::begin(a)));
      assert(a[0] == 1);
      assert(a[1] == 2);
    }
    { // Check one true element
      int a[] = {1};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a)));
      assert(a[0] == 1);
    }
    { // Check one false element
      int a[] = {2};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a)));
      assert(a[0] == 2);
    }
    { // Check two elements
      int a[] = {2, 1};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 1);
      assert(a[1] == 2);
    }
    { // Check mixed
      int a[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 5));
      assert(std::all_of(std::begin(a), std::begin(a) + 5, is_odd));
      assert(std::none_of(std::begin(a) + 5, std::end(a), is_odd));
      std::sort(std::begin(a), std::end(a));
      for (std::size_t i = 0; i != std::size(a); ++i)
        assert(a[i] == static_cast<int>(i + 1));
    }
    { // Check all false
      int a[] = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a)));
      std::sort(std::begin(a), std::end(a));
      for (std::size_t i = 0; i != std::size(a); ++i)
        assert(a[i] == static_cast<int>(2 * i));
    }
    { // Check all true
      int a[] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a)));
      std::sort(std::begin(a), std::end(a));
      for (std::size_t i = 0; i != std::size(a); ++i)
        assert(a[i] == static_cast<int>(2 * i + 1));
    }
    { // Check all true but first
      int a[] = {0, 1, 3, 5, 7, 9, 11, 13, 15, 17};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a) - 1));
      assert(std::all_of(std::begin(a), std::end(a) - 1, is_odd));
      assert(a[9] == 0);
    }
    { // Check all true but last
      int a[] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 0};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a) - 1));
      assert(std::all_of(std::begin(a), std::end(a) - 1, is_odd));
      assert(a[9] == 0);
    }
    { // Check all false but first
      int a[] = {1, 0, 2, 4, 6, 8, 10, 12, 14, 16};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 1);
      assert(std::none_of(std::begin(a) + 1, std::end(a), is_odd));
    }
    { // Check all false but last
      int a[] = {0, 2, 4, 6, 8, 10, 12, 14, 16, 1};
      auto r  = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 1);
      assert(std::none_of(std::begin(a) + 1, std::end(a), is_odd));
    }
    { // Check shuffled inputs of sampled sizes
      int a[1073];
      support::simple_random_generator randomness;
      runway_sample(std::size(a) + 1, [&](std::size_t n) {
        std::iota(std::begin(a), std::begin(a) + n, 0);
        support::shuffle(std::begin(a), std::begin(a) + n, randomness);
        auto r = std::partition(policy, Iter(std::begin(a)), Iter(std::begin(a) + n), is_odd);
        assert(r == Iter(std::begin(a) + n / 2));
        assert(std::all_of(std::begin(a), std::begin(a) + n / 2, is_odd));
        assert(std::none_of(std::begin(a) + n / 2, std::begin(a) + n, is_odd));
        // Verify that the elements are a permutation of the original ones.
        std::sort(std::begin(a), std::begin(a) + n);
        for (std::size_t i = 0; i != n; ++i)
          assert(a[i] == static_cast<int>(i));
      });
    }
  }
};

template <class Iter>
struct TestMoveOnly {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto is_odd  = [](const MoveOnly& x) { return x.get() % 2 == 1; };
    MoveOnly a[] = {3, 6, 0, 4, 1, 2, 5};
    auto r       = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
    assert(r == Iter(std::begin(a) + 3));
    assert(std::all_of(std::begin(a), std::begin(a) + 3, is_odd));
    assert(std::none_of(std::begin(a) + 3, std::end(a), is_odd));
    std::sort(std::begin(a), std::end(a));
    for (std::size_t i = 0; i != std::size(a); ++i)
      assert(a[i].get() == static_cast<int>(i));
  }
};

template <class Iter>
struct TestNonDefaultConstructible {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    using NDC   = NonDefaultConstructible;
    auto is_odd = [](const NDC& x) { return x.get() % 2 == 1; };
    NDC a[]     = {NDC(3), NDC(6), NDC(0), NDC(4), NDC(1), NDC(2), NDC(5)};
    auto r      = std::partition(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
    assert(r == Iter(std::begin(a) + 3));
    assert(std::all_of(std::begin(a), std::begin(a) + 3, is_odd));
    assert(std::none_of(std::begin(a) + 3, std::end(a), is_odd));
    std::sort(std::begin(a), std::end(a));
    for (std::size_t i = 0; i != std::size(a); ++i)
      assert(a[i].get() == static_cast<int>(i));
  }
};

template <class Iter>
struct TestString {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto is_odd = [](const std::string& s) { return (s.back() - '0') % 2 == 1; };
    support::simple_random_generator randomness;
    for (std::size_t size : {0, 1, 2, 3, 10, 100}) {
      std::vector<std::string> sorted(size);
      for (std::size_t i = 0; i < size; ++i) {
        std::string num = std::to_string(i);
        sorted[i]       = std::string(32 - num.size(), '0') + num;
      }
      std::vector<std::string> a = sorted;
      support::shuffle(a.begin(), a.end(), randomness);
      auto r = std::partition(policy, Iter(a.data()), Iter(a.data() + size), is_odd);
      assert(r == Iter(a.data() + size / 2));
      assert(std::all_of(a.begin(), a.begin() + size / 2, is_odd));
      assert(std::none_of(a.begin() + size / 2, a.end(), is_odd));
      std::sort(a.begin(), a.end());
      assert(a == sorted);
    }
  }
};

int main(int, char**) {
  types::for_each(types::forward_iterator_list<int*>{}, TestIteratorWithPolicies<TestInt>{});
  types::for_each(types::forward_iterator_list<MoveOnly*>{}, TestIteratorWithPolicies<TestMoveOnly>{});
  types::for_each(types::forward_iterator_list<NonDefaultConstructible*>{},
                  TestIteratorWithPolicies<TestNonDefaultConstructible>{});
  types::for_each(types::forward_iterator_list<std::string*>{}, TestIteratorWithPolicies<TestString>{});
  return 0;
}
