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

// template <class ExecutionPolicy, class ForwardIterator, class BinaryPredicate>
//   ForwardIterator unique(ExecutionPolicy&& exec,
//                          ForwardIterator first,
//                          ForwardIterator last,
//                          BinaryPredicate pred);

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

EXECUTION_POLICY_SFINAE_TEST(unique);

static_assert(sfinae_test_unique<int, int*, int*, bool (*)(int, int)>);
static_assert(!sfinae_test_unique<std::execution::parallel_policy, int*, int*, bool (*)(int, int)>);

// A type without any comparison operators.
struct NotEqualityComparable {
  int v;
};

template <class Iter>
struct TestInt {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    // Considers two values equivalent if they belong to the same decade.
    auto comp = [](int x, int y) { return x / 10 == y / 10; };
    { // Check the return type
      int a[]          = {0};
      decltype(auto) r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check empty
      int a[] = {1};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::begin(a)), comp);
      assert(r == Iter(std::begin(a)));
      assert(a[0] == 1);
    }
    { // Check one element
      int a[] = {1};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(r == Iter(std::end(a)));
      assert(a[0] == 1);
    }
    { // Check two, equivalent, the first one is kept
      int a[] = {11, 12};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 11);
    }
    { // Check two, not equivalent
      int a[] = {11, 21};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(r == Iter(std::end(a)));
      assert(a[0] == 11);
      assert(a[1] == 21);
    }
    { // Check mixed
      int a[] = {10, 11, 12, 20, 25, 13, 19, 30, 40};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(r == Iter(std::begin(a) + 5));
      assert(a[0] == 10);
      assert(a[1] == 20);
      assert(a[2] == 13);
      assert(a[3] == 30);
      assert(a[4] == 40);
    }
    { // Check checkerboard
      int a[] = {1, 21, 2, 22, 3};
      int e[] = {1, 21, 2, 22, 3};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(r == Iter(std::end(a)));
      assert(std::equal(std::begin(a), std::end(a), std::begin(e)));
    }
    { // Check all equivalent
      int a[10];
      std::iota(std::begin(a), std::end(a), 70);
      auto r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 70);
    }
    { // Check none equivalent
      int a[10];
      std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return 10 * v++; });
      auto r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(r == Iter(std::end(a)));
      for (std::size_t i = 0; i < std::size(a); ++i)
        assert(a[i] == static_cast<int>(10 * i));
    }
    { // Check the order of arguments passed to the predicate
      auto check_order = [](int x, int y) {
        assert(x < y);
        return x / 2 == y / 2;
      };
      int a[10];
      std::iota(std::begin(a), std::end(a), 0);
      auto r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), check_order);
      assert(r == Iter(std::begin(a) + 5));
      for (std::size_t i = 0; i < 5; ++i)
        assert(a[i] == static_cast<int>(2 * i));
    }
    { // Check iota'ed input sampled at different lengths, pred: x / 3 == y / 3
      int a[1073];
      runway_sample(std::size(a) + 1, [&](std::size_t n) {
        std::iota(std::begin(a), std::end(a), 0);
        // 0, 1, 2, 3, 4, 5, 6, ... -> 0, 3, 6, ...
        auto pred         = [](int x, int y) { return x / 3 == y / 3; };
        auto r            = std::unique(policy, Iter(std::begin(a)), Iter(std::begin(a) + n), pred);
        std::size_t count = (n + 2) / 3;
        assert(r == Iter(std::begin(a) + count));
        for (std::size_t i = 0; i < count; ++i)
          assert(a[i] == static_cast<int>(3 * i));
      });
    }
  }
};

template <class Iter>
struct TestNotEqualityComparable {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    // Considers two values equivalent if they belong to the same decade.
    auto comp = [](const NotEqualityComparable& x, const NotEqualityComparable& y) { return x.v / 10 == y.v / 10; };
    NotEqualityComparable a[] = {{1}, {2}, {11}, {3}, {31}, {32}};
    auto r                    = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
    assert(r == Iter(std::begin(a) + 4));
    assert(a[0].v == 1);
    assert(a[1].v == 11);
    assert(a[2].v == 3);
    assert(a[3].v == 31);
  }
};

template <class Iter>
struct TestString {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    // Considers two strings equivalent if they have the same length.
    auto pred = [](const std::string& x, const std::string& y) { return x.length() == y.length(); };
    for (std::size_t size : {0, 1, 2, 3, 10, 100}) {
      std::vector<std::string> data(size);
      for (std::size_t i = 0; i < size; ++i)
        // lengths: 1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 1, 1, ...
        data[i] = std::string(1 + (i / 3) % 3, static_cast<char>('a' + i % 26));

      std::vector<std::string> expected;
      std::unique_copy(data.begin(), data.end(), std::back_inserter(expected), pred);

      auto ret = std::unique(policy, Iter(data.data()), Iter(data.data() + data.size()), pred);

      assert(ret == Iter(data.data() + expected.size()));
      assert(std::equal(expected.begin(), expected.end(), data.begin()));
    }
  }
};

template <class Iter>
struct TestNonCopyable {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto comp = [](const std::unique_ptr<int>& x, const std::unique_ptr<int>& y) { return *x == *y; };
    { // Check the return type
      std::unique_ptr<int> a[] = {std::make_unique<int>(0)};
      decltype(auto) r         = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check mixed
      std::unique_ptr<int> a[] = {
          std::make_unique<int>(1),
          std::make_unique<int>(1),
          std::make_unique<int>(2),
          std::make_unique<int>(2),
          std::make_unique<int>(2),
          std::make_unique<int>(3)};
      auto r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)), comp);
      assert(r == Iter(std::begin(a) + 3));
      assert(*a[0] == 1);
      assert(*a[1] == 2);
      assert(*a[2] == 3);
    }
  }
};

int main(int, char**) {
  types::for_each(types::forward_iterator_list<int*>{}, TestIteratorWithPolicies<TestInt>{});
  types::for_each(
      types::forward_iterator_list<NotEqualityComparable*>{}, TestIteratorWithPolicies<TestNotEqualityComparable>{});
  types::for_each(types::forward_iterator_list<std::string*>{}, TestIteratorWithPolicies<TestString>{});
  types::for_each(types::forward_iterator_list<std::unique_ptr<int>*>{}, TestIteratorWithPolicies<TestNonCopyable>{});
  return 0;
}
