//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++17
// UNSUPPORTED: no-exceptions
// `check_assertion.h` requires Unix headers and regex support.
// REQUIRES: has-unix-headers
// UNSUPPORTED: no-localization

// UNSUPPORTED: libcpp-has-no-incomplete-pstl

// <algorithm>
// <numeric>
//
// Check that PSTL algorithms terminate on user-thrown exceptions.

#include <algorithm>
#include <numeric>
#include <memory>

#include "check_assertion.h"
#include "test_execution_policies.h"
#include "test_iterators.h"

template <class F>
void assert_non_throwing(F f) {
  // We wrap this whole test in EXPECT_STD_TERMINATE because if f() terminates, we want the test to pass,
  // since this signals proper handling of user exceptions in the PSTL.
  EXPECT_STD_TERMINATE([&] {
    bool threw = false;
    try {
      f();
    } catch (...) {
      threw = true;
    }
    // If nothing was thrown, call std::terminate() to pass the EXPECT_STD_TERMINATE assertion.
    // Otherwise, don't call std::terminate() to fail the assertion.
    if (!threw)
      std::terminate();
  });
}

struct ThrowToken {
  void activate() { active_ = true; }
  void deactivate() { active_ = false; }
  bool active() const { return active_; }

private:
  bool active_{false};
};

template <class Func>
struct on_scope_exit {
  explicit on_scope_exit(Func func) : func_(func) {}
  ~on_scope_exit() { func_(); }

private:
  Func func_;
};
template <class Func>
on_scope_exit(Func) -> on_scope_exit<Func>;

int main(int, char**) {
  test_execution_policies([&](auto&& policy) {
    int a[] = {1, 2, 3, 4};
    int b[] = {1, 2, 3};
    int n   = 2;
    int storage[999];
    int val  = 99;
    int init = 1;

    // We generate a certain number of "tokens" and we activate exactly one on each iteration. We then
    // throw in a given operation only when that token is active. That way we check that each argument
    // of the algorithm is handled properly.
    ThrowToken tokens[9];
    for (ThrowToken& t : tokens) {
      t.activate();
      on_scope_exit _([&] { t.deactivate(); });

      auto maybe_throw = [](ThrowToken const& token, auto f) {
        return [&token, f](auto... args) {
          if (token.active())
            throw 1;
          return f(args...);
        };
      };

      auto first1 = util::throw_on_move_iterator(std::begin(a), tokens[0].active() ? 1 : -1);
      auto mid1   = util::throw_on_move_iterator(std::begin(a) + 1, tokens[1].active() ? 1 : -1);
      auto last1  = util::throw_on_move_iterator(std::end(a), tokens[2].active() ? 1 : -1);
      auto first2 = util::throw_on_move_iterator(std::begin(b), tokens[3].active() ? 1 : -1);
      auto last2  = util::throw_on_move_iterator(std::end(b), tokens[4].active() ? 1 : -1);
      auto dest   = util::throw_on_move_iterator(std::begin(storage), tokens[5].active() ? 1 : -1);
      auto pred   = maybe_throw(tokens[6], [](auto...) -> bool { return false; });
      auto func1  = maybe_throw(tokens[7], [](auto...) -> int { return 0; });
      auto func2  = maybe_throw(tokens[8], [](auto...) -> int { return 0; });

      {
        // all_of(first, last, pred)
        assert_non_throwing([=, &policy] { (void)std::all_of(policy, std::move(first1), std::move(last1), pred); });

        // any_of(first, last, pred)
        assert_non_throwing([=, &policy] { (void)std::any_of(policy, std::move(first1), std::move(last1), pred); });

        // none_of(first, last, pred)
        assert_non_throwing([=, &policy] { (void)std::none_of(policy, std::move(first1), std::move(last1), pred); });
      }

      {
        // copy(first, last, dest)
        assert_non_throwing([=, &policy] {
          (void)std::copy(policy, std::move(first1), std::move(last1), std::move(dest));
        });

        // copy_n(first, n, dest)
        assert_non_throwing([=, &policy] { (void)std::copy_n(policy, std::move(first1), n, std::move(dest)); });
      }

      {
        // copy_if(first, last, dest, pred)
        assert_non_throwing([=, &policy] {
          (void)std::copy_if(policy, std::move(first1), std::move(last1), std::move(dest), pred);
        });
      }

      {
        // count(first, last, val)
        assert_non_throwing([=, &policy] { (void)std::count(policy, std::move(first1), std::move(last1), val); });

        // count_if(first, last, pred)
        assert_non_throwing([=, &policy] { (void)std::count_if(policy, std::move(first1), std::move(last1), pred); });
      }

      {
        // destroy(first, last)
        assert_non_throwing([=, &policy] { (void)std::destroy(policy, std::move(first1), std::move(last1)); });

        // destroy_n(first, n)
        assert_non_throwing([=, &policy] { (void)std::destroy_n(policy, std::move(first1), n); });
      }

      {
        // equal(first1, last1, first2)
        assert_non_throwing([=, &policy] {
          (void)std::equal(policy, std::move(first1), std::move(last1), std::move(first2));
        });

        // equal(first1, last1, first2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::equal(policy, std::move(first1), std::move(last1), std::move(first2), pred);
        });

        // equal(first1, last1, first2, last2)
        assert_non_throwing([=, &policy] {
          (void)std::equal(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2));
        });

        // equal(first1, last1, first2, last2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::equal(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), pred);
        });
      }

      {
        // fill(first, last, val)
        assert_non_throwing([=, &policy] { (void)std::fill(policy, std::move(first1), std::move(last1), val); });

        // fill_n(first, n, val)
        assert_non_throwing([=, &policy] { (void)std::fill_n(policy, std::move(first1), n, val); });
      }

      {
        // find(first, last, val)
        assert_non_throwing([=, &policy] { (void)std::find(policy, std::move(first1), std::move(last1), val); });

        // find_if(first, last, pred)
        assert_non_throwing([=, &policy] { (void)std::find_if(policy, std::move(first1), std::move(last1), pred); });

        // find_if_not(first, last, pred)
        assert_non_throwing([=, &policy] {
          (void)std::find_if_not(policy, std::move(first1), std::move(last1), pred);
        });
      }

      {
        // find_end(first1, last1, first2, last2)
        assert_non_throwing([=, &policy] {
          (void)std::find_end(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2));
        });

        // find_end(first1, last1, first2, last2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::find_end(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), pred);
        });
      }

      {
        // find_first_of(first1, last1, first2, last2)
        assert_non_throwing([=, &policy] {
          (void)std::find_first_of(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2));
        });

        // find_first_of(first1, last1, first2, last2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::find_first_of(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), pred);
        });
      }

      {
        // for_each(first, last, func)
        assert_non_throwing([=, &policy] { (void)std::for_each(policy, std::move(first1), std::move(last1), func1); });

        // for_each_n(first, n, func)
        assert_non_throwing([=, &policy] { (void)std::for_each_n(policy, std::move(first1), n, func1); });
      }

      {
        // generate(first, last, func)
        assert_non_throwing([=, &policy] { (void)std::generate(policy, std::move(first1), std::move(last1), func1); });

        // generate_n(first, n, func)
        assert_non_throwing([=, &policy] { (void)std::generate_n(policy, std::move(first1), n, func1); });
      }

      {
        // lexicographical_compare(first1, last1, first2, last2)
        assert_non_throwing([=, &policy] {
          (void)std::lexicographical_compare(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2));
        });

        // lexicographical_compare(first1, last1, first2, last2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::lexicographical_compare(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), pred);
        });
      }

      {
        // reverse(first, last)
        assert_non_throwing([=, &policy] { std::reverse(policy, std::move(first1), std::move(last1)); });
      }

      {
        // reverse_copy(first, last, dest)
        assert_non_throwing([=, &policy] {
          (void)std::reverse_copy(policy, std::move(first1), std::move(last1), std::move(dest));
        });
      }

      {
        // exclusive_scan(first, last, result, init)
        assert_non_throwing([=, &policy] {
          (void)std::exclusive_scan(policy, std::move(first1), std::move(last1), std::move(dest), val);
        });

        // exclusive_scan(first, last, result, init, binary)
        assert_non_throwing([=, &policy] {
          (void)std::exclusive_scan(policy, std::move(first1), std::move(last1), std::move(dest), val, func1);
        });

        // inclusive_scan(first, last, result)
        assert_non_throwing([=, &policy] {
          (void)std::inclusive_scan(policy, std::move(first1), std::move(last1), std::move(dest));
        });

        // inclusive_scan(first, last, result, binary)
        assert_non_throwing([=, &policy] {
          (void)std::inclusive_scan(policy, std::move(first1), std::move(last1), std::move(dest), func1);
        });

        // inclusive_scan(first, last, result, binary, init)
        assert_non_throwing([=, &policy] {
          (void)std::inclusive_scan(policy, std::move(first1), std::move(last1), std::move(dest), func1, val);
        });

        // transform_exclusive_scan(first, last, result, init, binary, unary)
        assert_non_throwing([=, &policy] {
          (void)std::transform_exclusive_scan(
              policy, std::move(first1), std::move(last1), std::move(dest), val, func1, func2);
        });

        // transform_inclusive_scan(first, last, result, binary, unary)
        assert_non_throwing([=, &policy] {
          (void)std::transform_inclusive_scan(
              policy, std::move(first1), std::move(last1), std::move(dest), func1, func2);
        });

        // transform_inclusive_scan(first, last, result, binary, unary, init)
        assert_non_throwing([=, &policy] {
          (void)std::transform_inclusive_scan(
              policy, std::move(first1), std::move(last1), std::move(dest), func1, func2, val);
        });
      }

      {
        // inplace_merge(first, mid, last)
        assert_non_throwing([=, &policy] {
          std::inplace_merge(policy, std::move(first1), std::move(mid1), std::move(last1));
        });

        // inplace_merge(first, mid, last, comp)
        assert_non_throwing([=, &policy] {
          std::inplace_merge(policy, std::move(first1), std::move(mid1), std::move(last1), pred);
        });
      }

      {
        // is_heap(first, last)
        assert_non_throwing([=, &policy] { (void)std::is_heap(policy, std::move(first1), std::move(last1)); });

        // is_heap(first, last, comp)
        assert_non_throwing([=, &policy] { (void)std::is_heap(policy, std::move(first1), std::move(last1), pred); });

        // is_heap_until(first, last)
        assert_non_throwing([=, &policy] { (void)std::is_heap_until(policy, std::move(first1), std::move(last1)); });

        // is_heap_until(first, last, comp)
        assert_non_throwing([=, &policy] {
          (void)std::is_heap_until(policy, std::move(first1), std::move(last1), pred);
        });
      }

      {
        // is_partitioned(first, last, pred)
        assert_non_throwing([=, &policy] {
          (void)std::is_partitioned(policy, std::move(first1), std::move(last1), pred);
        });

        // partition(first, last, pred)
        assert_non_throwing([=, &policy] { (void)std::partition(policy, std::move(first1), std::move(last1), pred); });

        // stable_partition(first, last, pred)
        assert_non_throwing([=, &policy] {
          (void)std::stable_partition(policy, std::move(first1), std::move(last1), pred);
        });

        // partition_copy(first, last, dest1, dest2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::partition_copy(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(dest), pred);
        });
      }

      {
        // max_element(first, last)
        assert_non_throwing([=, &policy] { (void)std::max_element(policy, std::move(first1), std::move(last1)); });

        // max_element(first, last, comp)
        assert_non_throwing([=, &policy] {
          (void)std::max_element(policy, std::move(first1), std::move(last1), pred);
        });

        // min_element(first, last)
        assert_non_throwing([=, &policy] { (void)std::min_element(policy, std::move(first1), std::move(last1)); });

        // min_element(first, last, comp)
        assert_non_throwing([=, &policy] {
          (void)std::min_element(policy, std::move(first1), std::move(last1), pred);
        });

        // minmax_element(first, last)
        assert_non_throwing([=, &policy] { (void)std::minmax_element(policy, std::move(first1), std::move(last1)); });

        // minmax_element(first, last, comp)
        assert_non_throwing([=, &policy] {
          (void)std::minmax_element(policy, std::move(first1), std::move(last1), pred);
        });
      }

      {
        // merge(first1, last1, first2, last2, dest)
        assert_non_throwing([=, &policy] {
          (void)std::merge(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest));
        });

        // merge(first1, last1, first2, last2, dest, comp)
        assert_non_throwing([=, &policy] {
          (void)std::merge(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest), pred);
        });
      }

      {
        // mismatch(first1, last1, first2)
        assert_non_throwing([=, &policy] {
          (void)std::mismatch(policy, std::move(first1), std::move(last1), std::move(first2));
        });

        // mismatch(first1, last1, first2, last2)
        assert_non_throwing([=, &policy] {
          (void)std::mismatch(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2));
        });

        // mismatch(first1, last1, first2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::mismatch(policy, std::move(first1), std::move(last1), std::move(first2), pred);
        });

        // mismatch(first1, last1, first2, last2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::mismatch(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), pred);
        });
      }

      {
        // adjacent_find(first, last)
        assert_non_throwing([=, &policy] { (void)std::adjacent_find(policy, std::move(first1), std::move(last1)); });

        // adjacent_find(first, last, pred)
        assert_non_throwing([=, &policy] {
          (void)std::adjacent_find(policy, std::move(first1), std::move(last1), pred);
        });
      }

      {
        // move(first, last, dest)
        assert_non_throwing([=, &policy] {
          (void)std::move(policy, std::move(first1), std::move(last1), std::move(dest));
        });
      }

      {
        // nth_element(first, nth, last)
        assert_non_throwing([=, &policy] {
          std::nth_element(policy, std::move(first1), std::move(mid1), std::move(last1));
        });

        // nth_element(first, nth, last, comp)
        assert_non_throwing([=, &policy] {
          std::nth_element(policy, std::move(first1), std::move(mid1), std::move(last1), pred);
        });
      }

      {
        // remove(first, last, val)
        assert_non_throwing([=, &policy] { (void)std::remove(policy, std::move(first1), std::move(last1), val); });

        // remove_copy(first, last, dest, val)
        assert_non_throwing([=, &policy] {
          (void)std::remove_copy(policy, std::move(first1), std::move(last1), std::move(dest), val);
        });

        // remove_copy_if(first, last, dest, pred)
        assert_non_throwing([=, &policy] {
          (void)std::remove_copy_if(policy, std::move(first1), std::move(last1), std::move(dest), pred);
        });

        // remove_if(first, last, pred)
        assert_non_throwing([=, &policy] { (void)std::remove_if(policy, std::move(first1), std::move(last1), pred); });
      }

      {
        // replace_if(first, last, pred, val)
        assert_non_throwing([=, &policy] {
          (void)std::replace_if(policy, std::move(first1), std::move(last1), pred, val);
        });

        // replace(first, last, val1, val2)
        assert_non_throwing([=, &policy] {
          (void)std::replace(policy, std::move(first1), std::move(last1), val, val);
        });

        // replace_copy_if(first, last, dest, pred, val)
        assert_non_throwing([=, &policy] {
          (void)std::replace_copy_if(policy, std::move(first1), std::move(last1), std::move(dest), pred, val);
        });

        // replace_copy(first, last, dest, val1, val2)
        assert_non_throwing([=, &policy] {
          (void)std::replace_copy(policy, std::move(first1), std::move(last1), std::move(dest), val, val);
        });
      }

      {
        // rotate(first, mid, last)
        assert_non_throwing([=, &policy] {
          (void)std::rotate(policy, std::move(first1), std::move(mid1), std::move(last1));
        });
      }

      {
        // rotate_copy(first, mid, last, dest)
        assert_non_throwing([=, &policy] {
          (void)std::rotate_copy(policy, std::move(first1), std::move(mid1), std::move(last1), std::move(dest));
        });
      }

      {
        // search(first1, last1, first2, last2)
        assert_non_throwing([=, &policy] {
          (void)std::search(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2));
        });

        // search(first1, last1, first2, last2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::search(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), pred);
        });
      }

      {
        // search_n(first, last, n, val)
        assert_non_throwing([=, &policy] { (void)std::search_n(policy, std::move(first1), std::move(last1), 1, 1); });

        // search_n(first, last, n, val, pred)
        assert_non_throwing([=, &policy] {
          (void)std::search_n(policy, std::move(first1), std::move(last1), 1, 1, pred);
        });
      }

      {
        // sort(first, last)
        assert_non_throwing([=, &policy] { (void)std::sort(policy, std::move(first1), std::move(last1)); });

        // sort(first, last, comp)
        assert_non_throwing([=, &policy] { (void)std::sort(policy, std::move(first1), std::move(last1), pred); });

        // stable_sort(first, last)
        assert_non_throwing([=, &policy] { (void)std::stable_sort(policy, std::move(first1), std::move(last1)); });

        // stable_sort(first, last, comp)
        assert_non_throwing([=, &policy] {
          (void)std::stable_sort(policy, std::move(first1), std::move(last1), pred);
        });

        // is_sorted(first, last)
        assert_non_throwing([=, &policy] { (void)std::is_sorted(policy, std::move(first1), std::move(last1)); });

        // is_sorted(first, last, comp)
        assert_non_throwing([=, &policy] { (void)std::is_sorted(policy, std::move(first1), std::move(last1), pred); });

        // is_sorted_until(first, last)
        assert_non_throwing([=, &policy] { (void)std::is_sorted_until(policy, std::move(first1), std::move(last1)); });

        // is_sorted_until(first, last, comp)
        assert_non_throwing([=, &policy] {
          (void)std::is_sorted_until(policy, std::move(first1), std::move(last1), pred);
        });
      }

      {
        // partial_sort(first, mid, last)
        assert_non_throwing([=, &policy] {
          (void)std::partial_sort(policy, std::move(first1), std::move(mid1), std::move(last1));
        });

        // partial_sort(first, mid, last, comp)
        assert_non_throwing([=, &policy] {
          (void)std::partial_sort(policy, std::move(first1), std::move(mid1), std::move(last1), pred);
        });

        // partial_sort_copy(first1, last1, first2, last2)
        assert_non_throwing([=, &policy] {
          (void)std::partial_sort_copy(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2));
        });

        // partial_sort_copy(first1, last1, first2, last2, comp)
        assert_non_throwing([=, &policy] {
          (void)std::partial_sort_copy(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), pred);
        });
      }

      {
        // transform(first, last, dest, func)
        assert_non_throwing([=, &policy] {
          (void)std::transform(policy, std::move(first1), std::move(last1), std::move(dest), func1);
        });

        // transform(first1, last1, first2, dest, func)
        assert_non_throwing([=, &policy] {
          (void)std::transform(policy, std::move(first1), std::move(last1), std::move(first2), std::move(dest), func1);
        });
      }

      {
        // transform_reduce(first1, last1, first2, init)
        assert_non_throwing([=, &policy] {
          (void)std::transform_reduce(policy, std::move(first1), std::move(last1), std::move(first2), init);
        });

        // transform_reduce(first1, last1, init, reduce, transform)
        assert_non_throwing([=, &policy] {
          (void)std::transform_reduce(policy, std::move(first1), std::move(last1), init, func1, func2);
        });

        // transform_reduce(first1, last1, first2, init, reduce, transform)
        assert_non_throwing([=, &policy] {
          (void)std::transform_reduce(
              policy, std::move(first1), std::move(last1), std::move(first2), init, func1, func2);
        });
      }

      {
        // reduce(first, last)
        assert_non_throwing([=, &policy] { (void)std::reduce(policy, std::move(first1), std::move(last1)); });

        // reduce(first, last, init)
        assert_non_throwing([=, &policy] { (void)std::reduce(policy, std::move(first1), std::move(last1), init); });

        // reduce(first, last, init, binop)
        assert_non_throwing([=, &policy] {
          (void)std::reduce(policy, std::move(first1), std::move(last1), init, func1);
        });
      }

      {
        // adjacent_difference(first, last, dest)
        assert_non_throwing([=, &policy] {
          (void)std::adjacent_difference(policy, std::move(first1), std::move(last1), std::move(dest));
        });

        // adjacent_difference(first, last, dest, op)
        assert_non_throwing([=, &policy] {
          (void)std::adjacent_difference(policy, std::move(first1), std::move(last1), std::move(dest), func1);
        });
      }

      {
        // uninitialized_default_construct(first, last)
        assert_non_throwing([=, &policy] {
          std::uninitialized_default_construct(policy, std::move(first1), std::move(last1));
        });

        // uninitialized_default_construct_n(first, n)
        assert_non_throwing([=, &policy] { std::uninitialized_default_construct_n(policy, std::move(first1), n); });

        // uninitialized_value_construct(first, last)
        assert_non_throwing([=, &policy] {
          std::uninitialized_value_construct(policy, std::move(first1), std::move(last1));
        });

        // uninitialized_value_construct_n(first, n)
        assert_non_throwing([=, &policy] { std::uninitialized_value_construct_n(policy, std::move(first1), n); });

        // uninitialized_fill(first, last, val)
        assert_non_throwing([=, &policy] {
          std::uninitialized_fill(policy, std::move(first1), std::move(last1), val);
        });

        // uninitialized_fill_n(first, n, val)
        assert_non_throwing([=, &policy] { std::uninitialized_fill_n(policy, std::move(first1), n, val); });
      }

      {
        // uninitialized_copy(first, last, dest)
        assert_non_throwing([=, &policy] {
          (void)std::uninitialized_copy(policy, std::move(first1), std::move(last1), std::move(dest));
        });

        // uninitialized_copy_n(first, n, dest)
        assert_non_throwing([=, &policy] {
          (void)std::uninitialized_copy_n(policy, std::move(first1), n, std::move(dest));
        });

        // uninitialized_move(first, last, dest)
        assert_non_throwing([=, &policy] {
          (void)std::uninitialized_move(policy, std::move(first1), std::move(last1), std::move(dest));
        });

        // uninitialized_move_n(first, n, dest)
        assert_non_throwing([=, &policy] {
          (void)std::uninitialized_move_n(policy, std::move(first1), n, std::move(dest));
        });
      }

      {
        // swap_ranges(first1, last1, first2)
        assert_non_throwing([=, &policy] {
          (void)std::swap_ranges(policy, std::move(first1), std::move(last1), std::move(first2));
        });
      }

      {
        // includes(first1, last1, first2, last2)
        assert_non_throwing([=, &policy] {
          (void)std::includes(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2));
        });

        // includes(first1, last1, first2, last2, pred)
        assert_non_throwing([=, &policy] {
          (void)std::includes(policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), pred);
        });
      }

      {
        // set_difference(first1, last1, first2, last2, dest)
        assert_non_throwing([=, &policy] {
          (void)std::set_difference(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest));
        });

        // set_difference(first1, last1, first2, last2, dest, pred)
        assert_non_throwing([=, &policy] {
          (void)std::set_difference(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest), pred);
        });
      }

      {
        // set_symmetric_difference(first1, last1, first2, last2, dest)
        assert_non_throwing([=, &policy] {
          (void)std::set_symmetric_difference(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest));
        });

        // set_symmetric_difference(first1, last1, first2, last2, dest, pred)
        assert_non_throwing([=, &policy] {
          (void)std::set_symmetric_difference(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest), pred);
        });
      }

      {
        // set_intersection(first1, last1, first2, last2, dest)
        assert_non_throwing([=, &policy] {
          (void)std::set_intersection(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest));
        });

        // set_intersection(first1, last1, first2, last2, dest, pred)
        assert_non_throwing([=, &policy] {
          (void)std::set_intersection(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest), pred);
        });
      }

      {
        // set_union(first1, last1, first2, last2, dest)
        assert_non_throwing([=, &policy] {
          (void)std::set_union(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest));
        });

        // set_union(first1, last1, first2, last2, dest, pred)
        assert_non_throwing([=, &policy] {
          (void)std::set_union(
              policy, std::move(first1), std::move(last1), std::move(first2), std::move(last2), std::move(dest), pred);
        });
      }

      {
        // unique(first, last)
        assert_non_throwing([=, &policy] { (void)std::unique(policy, std::move(first1), std::move(last1)); });

        // unique(first, last, pred)
        assert_non_throwing([=, &policy] { (void)std::unique(policy, std::move(first1), std::move(last1), pred); });

        // unique_copy(first, last, dest)
        assert_non_throwing([=, &policy] {
          (void)std::unique_copy(policy, std::move(first1), std::move(last1), std::move(dest));
        });

        // unique_copy(first, last, dest, pred)
        assert_non_throwing([=, &policy] {
          (void)std::unique_copy(policy, std::move(first1), std::move(last1), std::move(dest), pred);
        });
      }
    }
  });

  return 0;
}
