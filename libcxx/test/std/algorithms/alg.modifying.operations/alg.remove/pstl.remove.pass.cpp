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

// template <class ExecutionPolicy, class ForwardIterator, class T>
//   ForwardIterator remove(ExecutionPolicy&& exec,
//                          ForwardIterator first,
//                          ForwardIterator last,
//                          const T& value);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "test_execution_policies.h"
#include "test_iterators.h"
#include "runway_sample.h"
#include "test_macros.h"
#include "type_algorithms.h"

EXECUTION_POLICY_SFINAE_TEST(remove);

static_assert(sfinae_test_remove<int, int*, int*, int>);
static_assert(!sfinae_test_remove<std::execution::parallel_policy, int*, int*, int>);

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
      decltype(auto) r = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check empty
      int a[] = {1};
      auto r  = std::remove(policy, Iter(std::begin(a)), Iter(std::begin(a)), 1);
      assert(r == Iter(std::begin(a)));
      assert(a[0] == 1);
    }
    { // Check one removed
      int a[] = {1};
      auto r  = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::begin(a)));
    }
    { // Check one kept
      int a[] = {0};
      auto r  = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::end(a)));
      assert(a[0] == 0);
    }
    { // Check two, removed then kept
      int a[] = {1, 2};
      auto r  = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 2);
    }
    { // Check two, kept then removed
      int a[] = {2, 1};
      auto r  = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 2);
    }
    { // Check mixed, the relative order of the kept elements is preserved
      int a[] = {1, 2, 1, 3, 4, 5, 1, 1, 6};
      auto r  = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::begin(a) + 5));
      assert(a[0] == 2);
      assert(a[1] == 3);
      assert(a[2] == 4);
      assert(a[3] == 5);
      assert(a[4] == 6);
    }
    { // Check all removed
      int a[10] = {0};
      std::fill(std::begin(a), std::end(a), 1);
      auto r = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::begin(a)));
    }
    { // Check all kept
      int a[10] = {0};
      auto r    = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::end(a)));
      assert(std::count(std::begin(a), std::end(a), 0) == std::size(a));
    }
    { // Check all kept but first
      int a[10] = {0};
      std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return 2 * v++; });
      a[0]                = 1;
      int e[std::size(a)] = {0};
      std::copy(std::begin(a), std::end(a), std::begin(e));
      auto r = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::end(a) - 1));
      assert(std::equal(std::begin(a), std::end(a) - 1, std::begin(e) + 1));
    }
    { // Check all kept but last
      int a[10] = {0};
      std::generate(std::begin(a), std::end(a), [v = 0]() mutable { return 2 * v++; });
      a[std::size(a) - 1] = 1;
      int e[std::size(a)] = {0};
      std::copy(std::begin(a), std::end(a), std::begin(e));
      auto r = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::end(a) - 1));
      assert(std::equal(std::begin(a), std::end(a) - 1, std::begin(e)));
    }
    { // Check all removed but first
      int a[10] = {0};
      std::fill(std::begin(a), std::end(a), 1);
      a[0]   = 10;
      auto r = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 10);
    }
    { // Check all removed but last
      int a[10] = {0};
      std::fill(std::begin(a), std::end(a), 1);
      a[std::size(a) - 1] = 10;
      auto r              = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), 1);
      assert(r == Iter(std::begin(a) + 1));
      assert(a[0] == 10);
    }
    { // Check input of 0, 1, 2, 0, 1, 2, ... sampled at different lengths
      int a[1073];
      runway_sample(std::size(a) + 1, [&](std::size_t n) {
        for (std::size_t i = 0; i < n; ++i)
          a[i] = static_cast<int>(i % 3);
        auto r            = std::remove(policy, Iter(std::begin(a)), Iter(std::begin(a) + n), 1);
        std::size_t count = n - (n + 1) / 3;
        assert(r == Iter(std::begin(a) + count));
        for (std::size_t i = 0; i < count; ++i)
          assert(a[i] == (i % 2 == 0 ? 0 : 2));
      });
    }
  }
};

template <class Iter>
struct TestEqualityOnly {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    EqualityOnly a[] = {{1}, {2}, {1}, {3}, {1}};
    auto r           = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), EqualityOnly{1});
    assert(r == Iter(std::begin(a) + 2));
    assert(a[0].v == 2);
    assert(a[1].v == 3);
  }
};

template <class Iter>
struct TestString {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    std::string value = "c";
    for (std::size_t size : {0, 1, 2, 3, 10, 100}) {
      std::vector<std::string> data(size);
      for (std::size_t i = 0; i < size; ++i)
        data[i] = std::string(1, static_cast<char>('a' + i % 4)); // a, b, c, d, a, b, c, d, ...

      std::vector<std::string> expected;
      std::remove_copy(data.begin(), data.end(), std::back_inserter(expected), value);

      auto ret = std::remove(policy, Iter(data.data()), Iter(data.data() + data.size()), value);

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
      decltype(auto) r         = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), nullptr);
      static_assert(std::is_same_v<decltype(r), Iter>);
    }
    { // Check mixed
      std::unique_ptr<int> a[] = {
          nullptr, std::make_unique<int>(1), nullptr, nullptr, std::make_unique<int>(2), std::make_unique<int>(3)};
      auto r = std::remove(policy, Iter(std::begin(a)), Iter(std::end(a)), nullptr);
      assert(r == Iter(std::begin(a) + 3));
      assert(*a[0] == 1);
      assert(*a[1] == 2);
      assert(*a[2] == 3);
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
