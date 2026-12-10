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

// template <class ExecutionPolicy, class ForwardIterator>
//   ForwardIterator unique(ExecutionPolicy&& exec,
//                          ForwardIterator first,
//                          ForwardIterator last);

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

static_assert(sfinae_test_unique<int, int*, int*>);
static_assert(!sfinae_test_unique<std::execution::parallel_policy, int*, int*>);

// A type which provides only operator==.
struct EqualityOnly {
  int v;
  friend bool operator==(const EqualityOnly& lhs, const EqualityOnly& rhs) { return lhs.v == rhs.v; }
};

template <class Iter>
struct TestInt {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    { // Check the return type
      int a[]          = {0};
      decltype(auto) r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check empty
      int a[] = {1};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::begin(a)));
      assert(r == Iter(std::begin(a)));
      assert(a[0] == 1);
    }
    { // Check one element
      int a[] = {1};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::end(a)));
      assert(a[0] == 1);
    }
    { // Check two, equal
      int a[] = {1, 1};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 1);
    }
    { // Check two, different
      int a[] = {1, 2};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::end(a)));
      assert(a[0] == 1);
      assert(a[1] == 2);
    }
    { // Check mixed
      int a[] = {1, 1, 2, 2, 2, 3, 1, 1, 4};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::begin(a) + 5));
      assert(a[0] == 1);
      assert(a[1] == 2);
      assert(a[2] == 3);
      assert(a[3] == 1);
      assert(a[4] == 4);
    }
    { // Check checkerboard
      int a[] = {1, 2, 1, 2, 1};
      int e[] = {1, 2, 1, 2, 1};
      auto r  = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::end(a)));
      assert(std::equal(std::begin(a), std::end(a), std::begin(e)));
    }
    { // Check all equal
      int a[10];
      std::fill(std::begin(a), std::end(a), 7);
      auto r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 7);
    }
    { // Check all different
      int a[10];
      std::iota(std::begin(a), std::end(a), 0);
      auto r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::end(a)));
      for (std::size_t i = 0; i < std::size(a); ++i)
        assert(a[i] == static_cast<int>(i));
    }
    { // Check all equal but first
      int a[10];
      std::fill(std::begin(a), std::end(a), 7);
      a[0]   = 10;
      auto r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::begin(a) + 2));
      assert(a[0] == 10);
      assert(a[1] == 7);
    }
    { // Check all equal but last
      int a[10];
      std::fill(std::begin(a), std::end(a), 7);
      a[std::size(a) - 1] = 10;
      auto r              = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::begin(a) + 2));
      assert(a[0] == 7);
      assert(a[1] == 10);
    }
    { // Check input of groups of 3 equal elements sampled at different lengths
      int a[1073];
      runway_sample(std::size(a) + 1, [&](std::size_t n) {
        std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return v++ / 3; });
        auto r            = std::unique(policy, Iter(std::begin(a)), Iter(std::begin(a) + n));
        std::size_t count = (n + 2) / 3;
        assert(r == Iter(std::begin(a) + count));
        for (std::size_t i = 0; i < count; ++i)
          assert(a[i] == static_cast<int>(i));
      });
    }
  }
};

template <class Iter>
struct TestEqualityOnly {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    EqualityOnly a[] = {{1}, {1}, {2}, {1}, {3}, {3}};
    auto r           = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
    assert(r == Iter(std::begin(a) + 4));
    assert(a[0].v == 1);
    assert(a[1].v == 2);
    assert(a[2].v == 1);
    assert(a[3].v == 3);
  }
};

template <class Iter>
struct TestString {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    for (std::size_t size : {0, 1, 2, 3, 10, 100}) {
      std::vector<std::string> data(size);
      for (std::size_t i = 0; i < size; ++i)
        data[i] = std::string(1, static_cast<char>('a' + (i / 3) % 3)); // a, a, a, b, b, b, c, c, c, a, a, a, ...

      std::vector<std::string> expected;
      std::unique_copy(data.begin(), data.end(), std::back_inserter(expected));

      auto ret = std::unique(policy, Iter(data.data()), Iter(data.data() + data.size()));

      assert(ret == Iter(data.data() + expected.size()));
      assert(std::equal(expected.begin(), expected.end(), data.begin()));
    }
  }
};

template <class Iter>
struct TestNonCopyable {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    { // Check the return type
      std::unique_ptr<int> a[] = {std::make_unique<int>(0)};
      decltype(auto) r         = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check mixed, the kept elements are moved to the front
      std::unique_ptr<int> a[] = {
          std::make_unique<int>(1), nullptr, nullptr, std::make_unique<int>(2), nullptr, std::make_unique<int>(3)};
      auto r = std::unique(policy, Iter(std::begin(a)), Iter(std::end(a)));
      assert(r == Iter(std::begin(a) + 5));
      assert(*a[0] == 1);
      assert(a[1] == nullptr);
      assert(*a[2] == 2);
      assert(a[3] == nullptr);
      assert(*a[4] == 3);
    }
  }
};

int main(int, char**) {
  types::for_each(types::forward_iterator_list<int*>{}, TestIteratorWithPolicies<TestInt>{});
  types::for_each(types::forward_iterator_list<EqualityOnly*>{}, TestIteratorWithPolicies<TestEqualityOnly>{});
  types::for_each(types::forward_iterator_list<std::string*>{}, TestIteratorWithPolicies<TestString>{});
  types::for_each(types::forward_iterator_list<std::unique_ptr<int>*>{}, TestIteratorWithPolicies<TestNonCopyable>{});
  return 0;
}
