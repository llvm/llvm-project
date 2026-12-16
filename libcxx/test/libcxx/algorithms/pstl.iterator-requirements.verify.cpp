//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14
// REQUIRES: stdlib=libc++
// UNSUPPORTED: libcpp-has-no-incomplete-pstl

// <algorithm>
// <numeric>

// Make sure that all PSTL algorithms contain checks for iterator requirements.
// This is not a requirement from the Standard, but we strive to catch misuse in
// the PSTL both because we can, and because iterator category mistakes in the
// PSTL can lead to subtle bugs.

// Ignore spurious errors after the initial static_assert failure.
// ADDITIONAL_COMPILE_FLAGS: -Xclang -verify-ignore-unexpected=error

// We only diagnose this in C++20 and above because we implement the checks with concepts.
// UNSUPPORTED: c++17

#include <algorithm>
#include <cstddef>
#include <execution>
#include <numeric>
#include <memory>

#include "test_iterators.h"

using non_forward_iterator       = cpp17_input_iterator<int*>;
using non_bidirectional_iterator = forward_iterator<int*>;
using non_randomaccess_iterator  = bidirectional_iterator<int*>;
struct non_output_iterator : forward_iterator<int*> {
  constexpr int const& operator*() const; // prevent it from being an output iterator
};

void f(non_forward_iterator non_fwd,
       non_output_iterator non_output,
       non_bidirectional_iterator non_bidir,
       non_randomaccess_iterator non_random,
       std::execution::sequenced_policy pol) {
  auto pred     = [](auto&&...) -> bool { return true; };
  auto func     = [](auto&&...) -> int { return 1; };
  int* it       = nullptr;
  int* out      = nullptr;
  std::size_t n = 0;
  int val       = 0;

  {
    (void)std::any_of(pol, non_fwd, non_fwd, pred);  // expected-error@*:* {{static assertion failed: any_of}}
    (void)std::all_of(pol, non_fwd, non_fwd, pred);  // expected-error@*:* {{static assertion failed: all_of}}
    (void)std::none_of(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: none_of}}
  }

  {
    (void)std::copy(pol, non_fwd, non_fwd, it); // expected-error@*:* {{static assertion failed: copy}}
    (void)std::copy(pol, it, it, non_fwd);      // expected-error@*:* {{static assertion failed: copy}}
    (void)std::copy(pol, it, it, non_output);   // expected-error@*:* {{static assertion failed: copy}}
  }
  {
    (void)std::copy_if(pol, non_fwd, non_fwd, it, pred); // expected-error@*:* {{static assertion failed: copy_if}}
    (void)std::copy_if(pol, it, it, non_fwd, pred);      // expected-error@*:* {{static assertion failed: copy_if}}
    (void)std::copy_if(pol, it, it, non_output, pred);   // expected-error@*:* {{static assertion failed: copy_if}}
  }
  {
    (void)std::copy_n(pol, non_fwd, n, it);    // expected-error@*:* {{static assertion failed: copy_n}}
    (void)std::copy_n(pol, it, n, non_fwd);    // expected-error@*:* {{static assertion failed: copy_n}}
    (void)std::copy_n(pol, it, n, non_output); // expected-error@*:* {{static assertion failed: copy_n}}
  }

  {
    (void)std::count(pol, non_fwd, non_fwd, val);     // expected-error@*:* {{static assertion failed: count}}
    (void)std::count_if(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: count_if}}
  }

  {
    (void)std::destroy(pol, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: destroy}}
    (void)std::destroy_n(pol, non_fwd, n);     // expected-error@*:* {{static assertion failed: destroy_n}}
  }

  {
    (void)std::equal(pol, non_fwd, non_fwd, it);       // expected-error@*:* {{static assertion failed: equal}}
    (void)std::equal(pol, it, it, non_fwd);            // expected-error@*:* {{static assertion failed: equal}}
    (void)std::equal(pol, non_fwd, non_fwd, it, pred); // expected-error@*:* {{static assertion failed: equal}}
    (void)std::equal(pol, it, it, non_fwd, pred);      // expected-error@*:* {{static assertion failed: equal}}

    (void)std::equal(pol, non_fwd, non_fwd, it, it);       // expected-error@*:* {{static assertion failed: equal}}
    (void)std::equal(pol, it, it, non_fwd, non_fwd);       // expected-error@*:* {{static assertion failed: equal}}
    (void)std::equal(pol, non_fwd, non_fwd, it, it, pred); // expected-error@*:* {{static assertion failed: equal}}
    (void)std::equal(pol, it, it, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: equal}}
  }

  {
    (void)std::fill(pol, non_fwd, non_fwd, val); // expected-error@*:* {{static assertion failed: fill}}
    (void)std::fill_n(pol, non_fwd, n, val);     // expected-error@*:* {{static assertion failed: fill_n}}
  }

  {
    (void)std::find(pol, non_fwd, non_fwd, val);         // expected-error@*:* {{static assertion failed: find}}
    (void)std::find_if(pol, non_fwd, non_fwd, pred);     // expected-error@*:* {{static assertion failed: find_if}}
    (void)std::find_if_not(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: find_if_not}}
  }

  {
    (void)std::find_end(pol, it, it, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: find_end}}
    (void)std::find_end(
        pol, it, it, non_fwd, non_fwd, pred);           // expected-error@*:* {{static assertion failed: find_end}}
    (void)std::find_end(pol, non_fwd, non_fwd, it, it); // expected-error@*:* {{static assertion failed: find_end}}
    (void)std::find_end(
        pol, non_fwd, non_fwd, it, it, pred); // expected-error@*:* {{static assertion failed: find_end}}
  }

  {
    (void)std::find_first_of(
        pol, it, it, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: find_first_of}}
    (void)std::find_first_of(
        pol, it, it, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: find_first_of}}
    (void)std::find_first_of(
        pol, non_fwd, non_fwd, it, it); // expected-error@*:* {{static assertion failed: find_first_of}}
    (void)std::find_first_of(
        pol, non_fwd, non_fwd, it, it, pred); // expected-error@*:* {{static assertion failed: find_first_of}}
  }

  {
    (void)std::for_each(pol, non_fwd, non_fwd, func); // expected-error@*:* {{static assertion failed: for_each}}
    (void)std::for_each_n(pol, non_fwd, n, func);     // expected-error@*:* {{static assertion failed: for_each_n}}
  }

  {
    (void)std::generate(pol, non_fwd, non_fwd, func); // expected-error@*:* {{static assertion failed: generate}}
    (void)std::generate_n(pol, non_fwd, n, func);     // expected-error@*:* {{static assertion failed: generate_n}}
  }

  {
    (void)std::lexicographical_compare(
        pol, it, it, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: lexicographical_compare}}
    (void)std::lexicographical_compare(
        pol, it, it, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: lexicographical_compare}}
    (void)std::lexicographical_compare(
        pol, non_fwd, non_fwd, it, it); // expected-error@*:* {{static assertion failed: lexicographical_compare}}
    (void)std::lexicographical_compare(
        pol, non_fwd, non_fwd, it, it, pred); // expected-error@*:* {{static assertion failed: lexicographical_compare}}
  }

  {
    std::reverse(pol, non_bidir, non_bidir); // expected-error@*:* {{static assertion failed: reverse}}
  }

  {
    (void)std::reverse_copy(
        pol, non_bidir, non_bidir, it);            // expected-error@*:* {{static assertion failed: reverse_copy}}
    (void)std::reverse_copy(pol, it, it, non_fwd); // expected-error@*:* {{static assertion failed: reverse_copy}}
  }

  {
    (void)std::includes(pol, non_fwd, non_fwd, it, it); // expected-error@*:* {{static assertion failed: includes}}
    (void)std::includes(
        pol, it, it, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: includes}}
  }

  {
    (void)std::exclusive_scan(
        pol, non_fwd, non_fwd, it, val); // expected-error@*:* {{static assertion failed: exclusive_scan}}
    (void)std::exclusive_scan(
        pol, it, it, non_fwd, val); // expected-error@*:* {{static assertion failed: exclusive_scan}}
    (void)std::exclusive_scan(
        pol, non_fwd, non_fwd, it, val, func); // expected-error@*:* {{static assertion failed: exclusive_scan}}
    (void)std::exclusive_scan(
        pol, it, it, non_fwd, val, func); // expected-error@*:* {{static assertion failed: exclusive_scan}}
  }

  {
    (void)std::inclusive_scan(
        pol, non_fwd, non_fwd, it);                  // expected-error@*:* {{static assertion failed: inclusive_scan}}
    (void)std::inclusive_scan(pol, it, it, non_fwd); // expected-error@*:* {{static assertion failed: inclusive_scan}}
    (void)std::inclusive_scan(
        pol, non_fwd, non_fwd, it, func); // expected-error@*:* {{static assertion failed: inclusive_scan}}
    (void)std::inclusive_scan(
        pol, it, it, non_fwd, func); // expected-error@*:* {{static assertion failed: inclusive_scan}}
    (void)std::inclusive_scan(
        pol, non_fwd, non_fwd, it, func, val); // expected-error@*:* {{static assertion failed: inclusive_scan}}
    (void)std::inclusive_scan(
        pol, it, it, non_fwd, func, val); // expected-error@*:* {{static assertion failed: inclusive_scan}}
  }

  {
    (void)std::is_partitioned(
        pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: is_partitioned}}
  }

  {
    (void)std::partition(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: partition}}
    (void)std::stable_partition(
        pol, non_bidir, non_bidir, pred); // expected-error@*:* {{static assertion failed: stable_partition}}
    (void)std::partition_copy(
        pol, non_fwd, non_fwd, it, it, pred); // expected-error@*:* {{static assertion failed: partition_copy}}
    (void)std::partition_copy(
        pol, it, it, non_fwd, it, pred); // expected-error@*:* {{static assertion failed: partition_copy}}
    (void)std::partition_copy(
        pol, it, it, it, non_fwd, pred); // expected-error@*:* {{static assertion failed: partition_copy}}
    (void)std::partition_copy(
        pol, it, it, non_output, it, pred); // expected-error@*:* {{static assertion failed: partition_copy}}
    (void)std::partition_copy(
        pol, it, it, it, non_output, pred); // expected-error@*:* {{static assertion failed: partition_copy}}
  }

  {
    std::inplace_merge(
        pol, non_bidir, non_bidir, non_bidir); // expected-error@*:* {{static assertion failed: inplace_merge}}
    std::inplace_merge(
        pol, non_bidir, non_bidir, non_bidir, pred); // expected-error@*:* {{static assertion failed: inplace_merge}}
  }

  {
    (void)std::is_heap(pol, non_random, non_random);       // expected-error@*:* {{static assertion failed: is_heap}}
    (void)std::is_heap(pol, non_random, non_random, pred); // expected-error@*:* {{static assertion failed: is_heap}}
  }

  {
    (void)std::is_heap_until(
        pol, non_random, non_random); // expected-error@*:* {{static assertion failed: is_heap_until}}
    (void)std::is_heap_until(
        pol, non_random, non_random, pred); // expected-error@*:* {{static assertion failed: is_heap_until}}
  }

  {
    (void)std::is_sorted(pol, non_fwd, non_fwd);       // expected-error@*:* {{static assertion failed: is_sorted}}
    (void)std::is_sorted(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: is_sorted}}
  }

  {
    (void)std::is_sorted_until(
        pol, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: is_sorted_until}}
    (void)std::is_sorted_until(
        pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: is_sorted_until}}
  }

  {
    (void)std::merge(pol, non_fwd, non_fwd, it, it, out); // expected-error@*:* {{static assertion failed: merge}}
    (void)std::merge(pol, it, it, non_fwd, non_fwd, out); // expected-error@*:* {{static assertion failed: merge}}
    (void)std::merge(pol, it, it, it, it, non_output);    // expected-error@*:* {{static assertion failed: merge}}

    (void)std::merge(pol, non_fwd, non_fwd, it, it, out, pred); // expected-error@*:* {{static assertion failed: merge}}
    (void)std::merge(pol, it, it, non_fwd, non_fwd, out, pred); // expected-error@*:* {{static assertion failed: merge}}
    (void)std::merge(pol, it, it, it, it, non_output, pred);    // expected-error@*:* {{static assertion failed: merge}}
  }

  {
    (void)std::max_element(pol, non_fwd, non_fwd);       // expected-error@*:* {{static assertion failed: max_element}}
    (void)std::max_element(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: max_element}}
    (void)std::min_element(pol, non_fwd, non_fwd);       // expected-error@*:* {{static assertion failed: min_element}}
    (void)std::min_element(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: min_element}}
    (void)std::minmax_element(pol, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: minmax_element}}
    (void)std::minmax_element(
        pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: minmax_element}}
  }

  {
    (void)std::mismatch(pol, non_fwd, non_fwd, it); // expected-error@*:* {{static assertion failed: mismatch}}
    (void)std::mismatch(pol, it, it, non_fwd);      // expected-error@*:* {{static assertion failed: mismatch}}

    (void)std::mismatch(pol, non_fwd, non_fwd, it, it); // expected-error@*:* {{static assertion failed: mismatch}}
    (void)std::mismatch(pol, it, it, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: mismatch}}

    (void)std::mismatch(pol, non_fwd, non_fwd, it, pred); // expected-error@*:* {{static assertion failed: mismatch}}
    (void)std::mismatch(pol, it, it, non_fwd, pred);      // expected-error@*:* {{static assertion failed: mismatch}}

    (void)std::mismatch(
        pol, non_fwd, non_fwd, it, it, pred); // expected-error@*:* {{static assertion failed: mismatch}}
    (void)std::mismatch(
        pol, it, it, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: mismatch}}
  }

  {
    (void)std::adjacent_find(pol, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: adjacent_find}}
    (void)std::adjacent_find(
        pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: adjacent_find}}
  }

  {
    (void)std::move(pol, non_fwd, non_fwd, out); // expected-error@*:* {{static assertion failed: move}}
    (void)std::move(pol, it, it, non_fwd);       // expected-error@*:* {{static assertion failed: move}}
    (void)std::move(pol, it, it, non_output);    // expected-error@*:* {{static assertion failed: move}}
  }

  {
    std::nth_element(
        pol, non_random, non_random, non_random); // expected-error@*:* {{static assertion failed: nth_element}}
    std::nth_element(
        pol, non_random, non_random, non_random, pred); // expected-error@*:* {{static assertion failed: nth_element}}
  }

  {
    (void)std::remove_copy(
        pol, non_fwd, non_fwd, out, val);                 // expected-error@*:* {{static assertion failed: remove_copy}}
    (void)std::remove_copy(pol, it, it, non_fwd, val);    // expected-error@*:* {{static assertion failed: remove_copy}}
    (void)std::remove_copy(pol, it, it, non_output, val); // expected-error@*:* {{static assertion failed: remove_copy}}

    (void)std::remove_copy_if(
        pol, non_fwd, non_fwd, out, pred); // expected-error@*:* {{static assertion failed: remove_copy_if}}
    (void)std::remove_copy_if(
        pol, it, it, non_fwd, pred); // expected-error@*:* {{static assertion failed: remove_copy_if}}
    (void)std::remove_copy_if(
        pol, it, it, non_output, pred); // expected-error@*:* {{static assertion failed: remove_copy_if}}
  }

  {
    (void)std::remove(pol, non_fwd, non_fwd, val);     // expected-error@*:* {{static assertion failed: remove}}
    (void)std::remove_if(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: remove_if}}
  }

  {
    (void)std::replace_if(
        pol, non_fwd, non_fwd, pred, val);               // expected-error@*:* {{static assertion failed: replace_if}}
    (void)std::replace(pol, non_fwd, non_fwd, val, val); // expected-error@*:* {{static assertion failed: replace}}

    (void)std::replace_copy_if(
        pol, non_fwd, non_fwd, out, pred, val); // expected-error@*:* {{static assertion failed: replace_copy_if}}
    (void)std::replace_copy_if(
        pol, it, it, non_fwd, pred, val); // expected-error@*:* {{static assertion failed: replace_copy_if}}
    (void)std::replace_copy_if(
        pol, it, it, non_output, pred, val); // expected-error@*:* {{static assertion failed: replace_copy_if}}

    (void)std::replace_copy(
        pol, non_fwd, non_fwd, out, val, val); // expected-error@*:* {{static assertion failed: replace_copy}}
    (void)std::replace_copy(
        pol, it, it, non_fwd, val, val); // expected-error@*:* {{static assertion failed: replace_copy}}
    (void)std::replace_copy(
        pol, it, it, non_output, val, val); // expected-error@*:* {{static assertion failed: replace_copy}}
  }

  {
    (void)std::rotate(pol, non_fwd, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: rotate}}
  }

  {
    (void)std::shift_left(pol, non_fwd, non_fwd, 1);  // expected-error@*:* {{static assertion failed: shift_left}}
    (void)std::shift_right(pol, non_fwd, non_fwd, 1); // expected-error@*:* {{static assertion failed: shift_right}}
  }

  {
    (void)std::rotate_copy(
        pol, non_fwd, non_fwd, non_fwd, out);            // expected-error@*:* {{static assertion failed: rotate_copy}}
    (void)std::rotate_copy(pol, it, it, it, non_fwd);    // expected-error@*:* {{static assertion failed: rotate_copy}}
    (void)std::rotate_copy(pol, it, it, it, non_output); // expected-error@*:* {{static assertion failed: rotate_copy}}
  }

  {
    (void)std::search(pol, non_fwd, non_fwd, it, it); // expected-error@*:* {{static assertion failed: search}}
    (void)std::search(pol, it, it, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: search}}

    (void)std::search(pol, non_fwd, non_fwd, it, it, pred); // expected-error@*:* {{static assertion failed: search}}
    (void)std::search(pol, it, it, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: search}}
  }

  {
    (void)std::search_n(pol, non_fwd, non_fwd, 1, 1);       // expected-error@*:* {{static assertion failed: search_n}}
    (void)std::search_n(pol, non_fwd, non_fwd, 1, 1, pred); // expected-error@*:* {{static assertion failed: search_n}}
  }

  {
    (void)std::set_difference(
        pol, non_fwd, non_fwd, it, it, it); // expected-error@*:* {{static assertion failed: set_difference}}
    (void)std::set_difference(
        pol, it, it, non_fwd, non_fwd, it); // expected-error@*:* {{static assertion failed: set_difference}}
    (void)std::set_difference(
        pol, it, it, it, it, non_output); // expected-error@*:* {{static assertion failed: set_difference}}

    (void)std::set_difference(
        pol, non_fwd, non_fwd, it, it, it, pred); // expected-error@*:* {{static assertion failed: set_difference}}
    (void)std::set_difference(
        pol, it, it, non_fwd, non_fwd, it, pred); // expected-error@*:* {{static assertion failed: set_difference}}
    (void)std::set_difference(
        pol, it, it, it, it, non_output, pred); // expected-error@*:* {{static assertion failed: set_difference}}
  }

  {
    // expected-error@*:* {{static assertion failed: set_symmetric_difference}}
    (void)std::set_symmetric_difference(pol, non_fwd, non_fwd, it, it, it);
    // expected-error@*:* {{static assertion failed: set_symmetric_difference}}
    (void)std::set_symmetric_difference(pol, it, it, non_fwd, non_fwd, it);
    // expected-error@*:* {{static assertion failed: set_symmetric_difference}}
    (void)std::set_symmetric_difference(pol, it, it, it, it, non_output);

    // expected-error@*:* {{static assertion failed: set_symmetric_difference}}
    (void)std::set_symmetric_difference(pol, non_fwd, non_fwd, it, it, it, pred);
    // expected-error@*:* {{static assertion failed: set_symmetric_difference}}
    (void)std::set_symmetric_difference(pol, it, it, non_fwd, non_fwd, it, pred);
    // expected-error@*:* {{static assertion failed: set_symmetric_difference}}
    (void)std::set_symmetric_difference(pol, it, it, it, it, non_output, pred);
  }

  {
    (void)std::set_intersection(
        pol, non_fwd, non_fwd, it, it, it); // expected-error@*:* {{static assertion failed: set_intersection}}
    (void)std::set_intersection(
        pol, it, it, non_fwd, non_fwd, it); // expected-error@*:* {{static assertion failed: set_intersection}}
    (void)std::set_intersection(
        pol, it, it, it, it, non_output); // expected-error@*:* {{static assertion failed: set_intersection}}

    (void)std::set_intersection(
        pol, non_fwd, non_fwd, it, it, it, pred); // expected-error@*:* {{static assertion failed: set_intersection}}
    (void)std::set_intersection(
        pol, it, it, non_fwd, non_fwd, it, pred); // expected-error@*:* {{static assertion failed: set_intersection}}
    (void)std::set_intersection(
        pol, it, it, it, it, non_output, pred); // expected-error@*:* {{static assertion failed: set_intersection}}
  }

  {
    (void)std::set_union(
        pol, non_fwd, non_fwd, it, it, it); // expected-error@*:* {{static assertion failed: set_union}}
    (void)std::set_union(
        pol, it, it, non_fwd, non_fwd, it);                // expected-error@*:* {{static assertion failed: set_union}}
    (void)std::set_union(pol, it, it, it, it, non_output); // expected-error@*:* {{static assertion failed: set_union}}

    (void)std::set_union(
        pol, non_fwd, non_fwd, it, it, it, pred); // expected-error@*:* {{static assertion failed: set_union}}
    (void)std::set_union(
        pol, it, it, non_fwd, non_fwd, it, pred); // expected-error@*:* {{static assertion failed: set_union}}
    (void)std::set_union(
        pol, it, it, it, it, non_output, pred); // expected-error@*:* {{static assertion failed: set_union}}
  }

  {
    (void)std::partial_sort(
        pol, non_random, non_random, non_random); // expected-error@*:* {{static assertion failed: partial_sort}}
    (void)std::partial_sort(
        pol, non_random, non_random, non_random, pred); // expected-error@*:* {{static assertion failed: partial_sort}}
  }

  {
    (void)std::partial_sort_copy(
        pol, non_fwd, non_fwd, it, it); // expected-error@*:* {{static assertion failed: partial_sort_copy}}
    (void)std::partial_sort_copy(
        pol, it, it, non_random, non_random); // expected-error@*:* {{static assertion failed: partial_sort_copy}}
    (void)std::partial_sort_copy(
        pol, non_fwd, non_fwd, it, it, pred); // expected-error@*:* {{static assertion failed: partial_sort_copy}}
    (void)std::partial_sort_copy(
        pol, it, it, non_random, non_random, pred); // expected-error@*:* {{static assertion failed: partial_sort_copy}}
  }

  {
    (void)std::sort(pol, non_fwd, non_fwd);       // expected-error@*:* {{static assertion failed: sort}}
    (void)std::sort(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: sort}}
  }

  {
    (void)std::stable_sort(pol, non_fwd, non_fwd);       // expected-error@*:* {{static assertion failed: stable_sort}}
    (void)std::stable_sort(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: stable_sort}}
  }

  {
    (void)std::swap_ranges(pol, non_fwd, non_fwd, it); // expected-error@*:* {{static assertion failed: swap_ranges}}
    (void)std::swap_ranges(pol, it, it, non_fwd);      // expected-error@*:* {{static assertion failed: swap_ranges}}
  }

  {
    (void)std::transform(pol, non_fwd, non_fwd, out, func); // expected-error@*:* {{static assertion failed: transform}}
    (void)std::transform(pol, it, it, non_fwd, func);       // expected-error@*:* {{static assertion failed: transform}}
    (void)std::transform(pol, it, it, non_output, func);    // expected-error@*:* {{static assertion failed: transform}}

    (void)std::transform(
        pol, non_fwd, non_fwd, it, out, func);             // expected-error@*:* {{static assertion failed: transform}}
    (void)std::transform(pol, it, it, non_fwd, out, func); // expected-error@*:* {{static assertion failed: transform}}
    (void)std::transform(pol, it, it, it, non_fwd, func);  // expected-error@*:* {{static assertion failed: transform}}
    (void)std::transform(
        pol, it, it, it, non_output, func); // expected-error@*:* {{static assertion failed: transform}}
  }

  {
    (void)std::transform_exclusive_scan(
        pol,
        non_fwd,
        non_fwd,
        it,
        val,
        func,
        func); // expected-error@*:* {{static assertion failed: transform_exclusive_scan}}
    (void)std::transform_exclusive_scan(
        pol,
        it,
        it,
        non_fwd,
        val,
        func,
        func); // expected-error@*:* {{static assertion failed: transform_exclusive_scan}}
  }

  {
    (void)std::transform_inclusive_scan(
        pol,
        non_fwd,
        non_fwd,
        it,
        func,
        func); // expected-error@*:* {{static assertion failed: transform_inclusive_scan}}
    (void)std::transform_inclusive_scan(
        pol,
        it,
        it,
        non_fwd,
        func,
        func); // expected-error@*:* {{static assertion failed: transform_inclusive_scan}}
    (void)std::transform_inclusive_scan(
        pol,
        non_fwd,
        non_fwd,
        it,
        func,
        func,
        val); // expected-error@*:* {{static assertion failed: transform_inclusive_scan}}
    (void)std::transform_inclusive_scan(
        pol,
        it,
        it,
        non_fwd,
        func,
        func,
        val); // expected-error@*:* {{static assertion failed: transform_inclusive_scan}}
  }

  {
    (void)std::reduce(pol, non_fwd, non_fwd);            // expected-error@*:* {{static assertion failed: reduce}}
    (void)std::reduce(pol, non_fwd, non_fwd, val);       // expected-error@*:* {{static assertion failed: reduce}}
    (void)std::reduce(pol, non_fwd, non_fwd, val, func); // expected-error@*:* {{static assertion failed: reduce}}
  }

  {
    (void)std::transform_reduce(
        pol, non_fwd, non_fwd, it, val); // expected-error@*:* {{static assertion failed: transform_reduce}}
    (void)std::transform_reduce(
        pol, it, it, non_fwd, val); // expected-error@*:* {{static assertion failed: transform_reduce}}

    (void)std::transform_reduce(
        pol, non_fwd, non_fwd, it, val, func, func); // expected-error@*:* {{static assertion failed: transform_reduce}}
    (void)std::transform_reduce(
        pol, it, it, non_fwd, val, func, func); // expected-error@*:* {{static assertion failed: transform_reduce}}

    (void)std::transform_reduce(
        pol, non_fwd, non_fwd, val, func, func); // expected-error@*:* {{static assertion failed: transform_reduce}}
  }

  {
    (void)std::adjacent_difference(
        pol, it, it, non_fwd); // expected-error@*:* {{static assertion failed: adjacent_difference}}
    (void)std::adjacent_difference(
        pol, it, it, non_fwd, func); // expected-error@*:* {{static assertion failed: adjacent_difference}}
    (void)std::adjacent_difference(
        pol, non_fwd, non_fwd, it); // expected-error@*:* {{static assertion failed: adjacent_difference}}
    (void)std::adjacent_difference(
        pol, non_fwd, non_fwd, it, func); // expected-error@*:* {{static assertion failed: adjacent_difference}}
  }

  {
    std::uninitialized_default_construct(
        pol, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: uninitialized_default_construct}}
    std::uninitialized_default_construct_n(
        pol, non_fwd, n); // expected-error@*:* {{static assertion failed: uninitialized_default_construct_n}}
    std::uninitialized_value_construct(
        pol, non_fwd, non_fwd); // expected-error@*:* {{static assertion failed: uninitialized_value_construct}}
    std::uninitialized_value_construct_n(
        pol, non_fwd, n); // expected-error@*:* {{static assertion failed: uninitialized_value_construct_n}}
    std::uninitialized_fill(
        pol, non_fwd, non_fwd, val); // expected-error@*:* {{static assertion failed: uninitialized_fill}}
    std::uninitialized_fill_n(
        pol, non_fwd, n, val); // expected-error@*:* {{static assertion failed: uninitialized_fill_n}}
  }

  {
    std::uninitialized_copy(
        pol, non_fwd, non_fwd, it);                // expected-error@*:* {{static assertion failed: uninitialized_copy}}
    std::uninitialized_copy(pol, it, it, non_fwd); // expected-error@*:* {{static assertion failed: uninitialized_copy}}
    std::uninitialized_copy_n(
        pol, non_fwd, n, it); // expected-error@*:* {{static assertion failed: uninitialized_copy_n}}
    std::uninitialized_copy_n(
        pol, it, n, non_fwd); // expected-error@*:* {{static assertion failed: uninitialized_copy_n}}
    std::uninitialized_move(
        pol, non_fwd, non_fwd, it);                // expected-error@*:* {{static assertion failed: uninitialized_move}}
    std::uninitialized_move(pol, it, it, non_fwd); // expected-error@*:* {{static assertion failed: uninitialized_move}}
    std::uninitialized_move_n(
        pol, non_fwd, n, it); // expected-error@*:* {{static assertion failed: uninitialized_move_n}}
    std::uninitialized_move_n(
        pol, it, n, non_fwd); // expected-error@*:* {{static assertion failed: uninitialized_move_n}}
  }

  {
    (void)std::unique(pol, non_fwd, non_fwd);       // expected-error@*:* {{static assertion failed: unique}}
    (void)std::unique(pol, non_fwd, non_fwd, pred); // expected-error@*:* {{static assertion failed: unique}}
  }

  {
    (void)std::unique_copy(pol, non_fwd, non_fwd, out); // expected-error@*:* {{static assertion failed: unique_copy}}
    (void)std::unique_copy(pol, it, it, non_fwd);       // expected-error@*:* {{static assertion failed: unique_copy}}
    (void)std::unique_copy(pol, it, it, non_output);    // expected-error@*:* {{static assertion failed: unique_copy}}

    (void)std::unique_copy(
        pol, non_fwd, non_fwd, out, pred);              // expected-error@*:* {{static assertion failed: unique_copy}}
    (void)std::unique_copy(pol, it, it, non_fwd, pred); // expected-error@*:* {{static assertion failed: unique_copy}}
    (void)std::unique_copy(
        pol, it, it, non_output, pred); // expected-error@*:* {{static assertion failed: unique_copy}}
  }
}
