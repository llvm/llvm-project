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
//           class ForwardOutIterator1,
//           class ForwardOutIterator2,
//           class Predicate>
//   pair<ForwardOutIterator1, ForwardOutIterator2>
//   partition_copy(ExecutionPolicy&& exec,
//                  ForwardIterator first,
//                  ForwardIterator last,
//                  ForwardOutIterator1 out_true,
//                  ForwardOutIterator2 out_false,
//                  Predicate pred);

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "constexpr_random.h"
#include "copy_move_types.h"
#include "runway_sample.h"
#include "test_execution_policies.h"
#include "test_iterators.h"
#include "test_macros.h"
#include "type_algorithms.h"

EXECUTION_POLICY_SFINAE_TEST(partition_copy);

static_assert(sfinae_test_partition_copy<int, int*, int*, int*, int*, bool (*)(int)>);
static_assert(!sfinae_test_partition_copy<std::execution::parallel_policy, int*, int*, int*, int*, bool (*)(int)>);

template <class Iter1, class Iter2>
struct TestInt {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    auto is_odd = [](int i) { return i % 2 == 1; };
    { // Check the return type
      int a[]             = {0};
      int t[std::size(a)] = {0};
      int f[std::size(a)] = {0};
      decltype(auto) r    = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      static_assert(std::is_same_v<decltype(r), std::pair<Iter2, Iter2>>);
    }
    { // Check empty range
      int a[] = {1, 2};
      int t[] = {-1};
      int f[] = {-1};
      auto r  = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::begin(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::begin(t)));
      assert(r.second == Iter2(std::begin(f)));
      assert(t[0] == -1);
      assert(f[0] == -1);
    }
    { // Check one true element
      int a[] = {1};
      int t[] = {-1};
      int f[] = {-1};
      auto r  = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::end(t)));
      assert(r.second == Iter2(std::begin(f)));
      assert(t[0] == 1);
      assert(f[0] == -1);
    }
    { // Check one false element
      int a[] = {0};
      int t[] = {-1};
      int f[] = {-1};
      auto r  = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::begin(t)));
      assert(r.second == Iter2(std::end(f)));
      assert(t[0] == -1);
      assert(f[0] == 0);
    }
    { // Check two elements
      int a[] = {2, 1};
      int t[] = {-1, -1};
      int f[] = {-1, -1};
      auto r  = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::begin(t) + 1));
      assert(r.second == Iter2(std::begin(f) + 1));
      assert(t[0] == 1);
      assert(t[1] == -1);
      assert(f[0] == 2);
      assert(f[1] == -1);
    }
    { // Check equal sizes
      int a[]   = {1, 2, 3, 4, 6, 8, 5, 7};
      int t[4]  = {0};
      int f[4]  = {0};
      int et[4] = {1, 3, 5, 7};
      int ef[4] = {2, 4, 6, 8};
      auto r    = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::end(t)));
      assert(r.second == Iter2(std::end(f)));
      assert(std::equal(std::begin(t), std::end(t), std::begin(et)));
      assert(std::equal(std::begin(f), std::end(f), std::begin(ef)));
    }
    { // Check mixed
      int a[]   = {1, 2, 3, 4, 5, 6, 7, 8, 9};
      int t[5]  = {0};
      int f[4]  = {0};
      int et[5] = {1, 3, 5, 7, 9};
      int ef[4] = {2, 4, 6, 8};
      auto r    = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::end(t)));
      assert(r.second == Iter2(std::end(f)));
      assert(std::equal(std::begin(t), std::end(t), std::begin(et)));
      assert(std::equal(std::begin(f), std::end(f), std::begin(ef)));
    }
    { // Check all false
      int a[]             = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18};
      int t[]             = {-1};
      int f[std::size(a)] = {0};
      auto r              = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::begin(t)));
      assert(r.second == Iter2(std::end(f)));
      assert(t[0] == -1);
      assert(std::equal(std::begin(a), std::end(a), std::begin(f)));
    }
    { // Check all true
      int a[]             = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
      int t[std::size(a)] = {0};
      int f[]             = {-1};
      auto r              = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::end(t)));
      assert(r.second == Iter2(std::begin(f)));
      assert(std::equal(std::begin(a), std::end(a), std::begin(t)));
      assert(f[0] == -1);
    }
    { // Check all true but first
      int a[] = {10, 1, 3, 5, 7, 9, 11, 13, 15, 17};
      int t[std::size(a) - 1];
      int f[1];
      auto r = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::end(t)));
      assert(r.second == Iter2(std::end(f)));
      assert(std::equal(std::begin(a) + 1, std::end(a), std::begin(t)));
      assert(f[0] == 10);
    }
    { // Check all true but last
      int a[] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 10};
      int t[std::size(a) - 1];
      int f[1];
      auto r = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::end(t)));
      assert(r.second == Iter2(std::end(f)));
      assert(std::equal(std::begin(a), std::end(a) - 1, std::begin(t)));
      assert(f[0] == 10);
    }
    { // Check all false but first
      int a[] = {11, 0, 2, 4, 6, 8, 10, 12, 14, 16};
      int t[1];
      int f[std::size(a) - 1];
      auto r = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::end(t)));
      assert(r.second == Iter2(std::end(f)));
      assert(t[0] == 11);
      assert(std::equal(std::begin(a) + 1, std::end(a), std::begin(f)));
    }
    { // Check all false but last
      int a[] = {0, 2, 4, 6, 8, 10, 12, 14, 16, 11};
      int t[1];
      int f[std::size(a) - 1];
      auto r = std::partition_copy(
          policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
      assert(r.first == Iter2(std::end(t)));
      assert(r.second == Iter2(std::end(f)));
      assert(t[0] == 11);
      assert(std::equal(std::begin(a), std::end(a) - 1, std::begin(f)));
    }
    { // Check shuffled inputs of sampled sizes
      int a[1073];
      int t[std::size(a)];
      int f[std::size(a)];
      int et[std::size(a)];
      int ef[std::size(a)];
      support::simple_random_generator randomness;
      runway_sample(std::size(a) + 1, [&](std::size_t n) {
        std::iota(std::begin(a), std::begin(a) + n, 0);
        support::shuffle(std::begin(a), std::begin(a) + n, randomness);
        std::copy_if(std::begin(a), std::begin(a) + n, std::begin(et), is_odd);
        std::remove_copy_if(std::begin(a), std::begin(a) + n, std::begin(ef), is_odd);
        std::fill(std::begin(t), std::end(t), -1);
        std::fill(std::begin(f), std::end(f), -1);
        auto r = std::partition_copy(
            policy, Iter1(std::begin(a)), Iter1(std::begin(a) + n), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
        std::size_t num_true  = n / 2;
        std::size_t num_false = n - num_true;
        assert(r.first == Iter2(std::begin(t) + num_true));
        assert(r.second == Iter2(std::begin(f) + num_false));
        assert(std::equal(std::begin(t), std::begin(t) + num_true, std::begin(et)));
        assert(std::equal(std::begin(f), std::begin(f) + num_false, std::begin(ef)));
      });
    }
  }
};

template <class Iter1, class Iter2>
struct TestNonDefaultConstructible {
  template <class ExecutionPolicy>
  void operator()(ExecutionPolicy&& policy) {
    using NDC      = NonDefaultConstructible;
    auto is_odd    = [](const NDC& x) { return x.get() % 2 == 1; };
    const NDC a[]  = {NDC(3), NDC(6), NDC(0), NDC(4), NDC(1), NDC(2), NDC(5)};
    NDC t[]        = {NDC(-1), NDC(-1), NDC(-1), NDC(-1)};
    NDC f[]        = {NDC(-1), NDC(-1), NDC(-1), NDC(-1), NDC(-1)};
    const NDC et[] = {NDC(3), NDC(1), NDC(5), NDC(-1)};
    const NDC ef[] = {NDC(6), NDC(0), NDC(4), NDC(2), NDC(-1)};
    auto r         = std::partition_copy(
        policy, Iter1(std::begin(a)), Iter1(std::end(a)), Iter2(std::begin(t)), Iter2(std::begin(f)), is_odd);
    assert(r.first == Iter2(std::begin(t) + 3));
    assert(r.second == Iter2(std::begin(f) + 4));
    assert(std::equal(std::begin(t), std::end(t), std::begin(et)));
    assert(std::equal(std::begin(f), std::end(f), std::begin(ef)));
  }
};

template <class Iter1, class Iter2>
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
      std::vector<std::string> et;
      std::vector<std::string> ef;
      std::copy_if(a.begin(), a.end(), std::back_inserter(et), is_odd);
      std::remove_copy_if(a.begin(), a.end(), std::back_inserter(ef), is_odd);
      std::vector<std::string> t(et.size());
      std::vector<std::string> f(ef.size());
      auto r = std::partition_copy(
          policy, Iter1(a.data()), Iter1(a.data() + size), Iter2(t.data()), Iter2(f.data()), is_odd);
      assert(r.first == Iter2(t.data() + t.size()));
      assert(r.second == Iter2(f.data() + f.size()));
      assert(t == et);
      assert(f == ef);
    }
  }
};

int main(int, char**) {
  types::for_each(types::forward_iterator_list<const int*>{}, types::apply_type_identity{[](auto v) {
                    using Iter = typename decltype(v)::type;
                    types::for_each(
                        types::forward_iterator_list<int*>{},
                        TestIteratorWithPolicies<types::partial_instantiation<TestInt, Iter>::template apply>{});
                  }});
  types::for_each(
      types::forward_iterator_list<const NonDefaultConstructible*>{}, types::apply_type_identity{[](auto v) {
        using Iter = typename decltype(v)::type;
        types::for_each(types::forward_iterator_list<NonDefaultConstructible*>{},
                        TestIteratorWithPolicies<
                            types::partial_instantiation<TestNonDefaultConstructible, Iter>::template apply>{});
      }});
  types::for_each(types::forward_iterator_list<const std::string*>{}, types::apply_type_identity{[](auto v) {
                    using Iter = typename decltype(v)::type;
                    types::for_each(
                        types::forward_iterator_list<std::string*>{},
                        TestIteratorWithPolicies<types::partial_instantiation<TestString, Iter>::template apply>{});
                  }});
  return 0;
}
