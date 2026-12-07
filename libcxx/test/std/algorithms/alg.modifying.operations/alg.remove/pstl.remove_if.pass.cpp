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

// template <class ExecutionPolicy, class ForwardIterator, class Predicate>
//   ForwardIterator remove_if(ExecutionPolicy&& exec,
//                             ForwardIterator first,
//                             ForwardIterator last,
//                             Predicate pred);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "test_execution_policies.h"
#include "test_iterators.h"
#include "runway_sample.h"
#include "test_macros.h"
#include "type_algorithms.h"

EXECUTION_POLICY_SFINAE_TEST(remove_if);

static_assert(sfinae_test_remove_if<int, int*, int*, bool (*)(int)>);
static_assert(!sfinae_test_remove_if<std::execution::parallel_policy, int*, int*, bool (*)(int)>);

template <class Iter>
struct TestInt {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto is_odd = [](int i) { return i % 2 == 1; };
    { // Check the return type
      int a[]          = {0};
      decltype(auto) r = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check empty
      int a[] = {1};
      auto r  = std::remove_if(policy, Iter(std::begin(a)), Iter(std::begin(a)), is_odd);
      assert(r == Iter(std::begin(a)));
      assert(a[0] == 1);
    }
    { // Check one removed
      int a[] = {1};
      auto r  = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a)));
    }
    { // Check one kept
      int a[] = {0};
      auto r  = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a)));
      assert(a[0] == 0);
    }
    { // Check two, removed then kept
      int a[] = {1, 2};
      auto r  = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 2);
    }
    { // Check two, kept then removed
      int a[] = {2, 1};
      auto r  = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 2);
    }
    { // Check mixed, the relative order of the kept elements is preserved
      int a[] = {1, 2, 3, 4, 6, 8, 5, 7, 9};
      auto r  = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 4));
      assert(a[0] == 2);
      assert(a[1] == 4);
      assert(a[2] == 6);
      assert(a[3] == 8);
    }
    { // Check all removed
      int a[10] = {0};
      std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return 1 + 2 * v++; });
      auto r = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a)));
    }
    { // Check all kept
      int a[10] = {0};
      std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return 2 * v++; });
      int e[std::size(a)] = {0};
      std::copy(std::begin(a), std::end(a), std::begin(e));
      auto r = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a)));
      assert(std::equal(std::begin(a), std::end(a), std::begin(e)));
    }
    { // Check all kept but first
      int a[10] = {0};
      std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return 2 * v++; });
      a[0]                = 11;
      int e[std::size(a)] = {0};
      std::copy(std::begin(a), std::end(a), std::begin(e));
      auto r = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a) - 1));
      assert(std::equal(std::begin(a), std::end(a) - 1, std::begin(e) + 1));
    }
    { // Check all kept but last
      int a[10] = {0};
      std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return 2 * v++; });
      a[std::size(a) - 1] = 11;
      int e[std::size(a)] = {0};
      std::copy(std::begin(a), std::end(a), std::begin(e));
      auto r = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::end(a) - 1));
      assert(std::equal(std::begin(a), std::end(a) - 1, std::begin(e)));
    }
    { // Check all removed but first
      int a[10] = {0};
      std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return 1 + 2 * v++; });
      a[0]   = 10;
      auto r = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 10);
    }
    { // Check all removed but last
      int a[10] = {0};
      std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return 1 + 2 * v++; });
      a[std::size(a) - 1] = 10;
      auto r              = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 10);
    }
    { // Check iota'ed input sampled at different lengths, pred: x % 3 != 0
      int a[1073];
      runway_sample(std::size(a) + 1, [&](std::size_t n) {
        std::iota(std::begin(a), std::end(a), 0);
        auto pred         = [](int x) { return x % 3 != 0; };
        auto r            = std::remove_if(policy, Iter(std::begin(a)), Iter(std::begin(a) + n), pred);
        std::size_t count = (n + 2) / 3;
        assert(r == Iter(std::begin(a) + count));
        for (std::size_t i = 0; i < count; ++i)
          assert(a[i] == static_cast<int>(3 * i));
        for (std::size_t i = n; i < std::size(a); ++i)
          assert(a[i] == static_cast<int>(i));
      });
    }
  }
};

template <class Iter>
struct TestString {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto pred = [](const std::string& s) { return s[0] % 2 == 0; };
    for (std::size_t size : {0, 1, 2, 3, 10, 100}) {
      std::vector<std::string> data(size);
      for (std::size_t i = 0; i < size; ++i)
        data[i] = std::string(1, static_cast<char>('a' + i % 26));

      std::vector<std::string> expected;
      std::copy_if(data.begin(), data.end(), std::back_inserter(expected), [&](auto& s) { return !pred(s); });

      auto ret = std::remove_if(policy, Iter(data.data()), Iter(data.data() + data.size()), pred);

      assert(ret == Iter(data.data() + expected.size()));
      assert(std::equal(expected.begin(), expected.end(), data.begin()));
    }
  }
};

template <class Iter>
struct TestNonCopyable {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto is_odd = [](const std::unique_ptr<int>& p) { return *p % 2 == 1; };
    { // Check the return type
      std::unique_ptr<int> a[] = {std::make_unique<int>(0)};
      decltype(auto) r         = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check mixed, the kept elements are moved to the front
      std::unique_ptr<int> a[] = {
          std::make_unique<int>(1),
          std::make_unique<int>(2),
          std::make_unique<int>(3),
          std::make_unique<int>(4),
          std::make_unique<int>(5),
          std::make_unique<int>(6)};
      auto r = std::remove_if(policy, Iter(std::begin(a)), Iter(std::end(a)), is_odd);
      assert(r == Iter(std::begin(a) + 3));
      assert(*a[0] == 2);
      assert(*a[1] == 4);
      assert(*a[2] == 6);
    }
  }
};

int main(int, char**) {
  types::for_each(types::forward_iterator_list<int*>{}, TestIteratorWithPolicies<TestInt>{});
  types::for_each(types::forward_iterator_list<std::string*>{}, TestIteratorWithPolicies<TestString>{});
  types::for_each(types::forward_iterator_list<std::unique_ptr<int>*>{}, TestIteratorWithPolicies<TestNonCopyable>{});
  return 0;
}
