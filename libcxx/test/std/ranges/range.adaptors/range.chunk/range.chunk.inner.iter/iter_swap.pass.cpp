//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <ranges>

//   V models only input_range:
//     friend constexpr void iter_swap(const inner_iterator& x, const inner_iterator& y)
//       noexcept(noexcept(ranges::iter_swap(x.parent_->current_.value(), y.parent_->current_.value())))
//       requires indirectly_swappable<iterator_t<V>>;

#include <algorithm>
#include <cassert>
#include <iterator>
#include <ranges>
#include <vector>

#include "test_iterators.h"

constexpr bool test() {
  std::vector<int> vector_a = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int> vector_b = {9, 10, 11, 12, 13, 14, 15, 16};

  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_a =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_a.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_a.end()))) |
          std::views::chunk(3);
  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_b =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_b.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_b.end()))) |
          std::views::chunk(3);

  // Test `friend constexpr void iter_swap(const inner_iterator&, const inner_iterator&)`
  {
    for (auto outer_iterator_a = chunked_a.begin(), outer_iterator_b = chunked_b.begin(); 
         outer_iterator_a != chunked_a.end() && outer_iterator_b != chunked_b.end(); 
         ++outer_iterator_a, ++outer_iterator_b)
      for (auto inner_iterator_a = (*outer_iterator_a).begin(), inner_iterator_b = (*outer_iterator_b).begin();
           inner_iterator_a != (*outer_iterator_a).end() && inner_iterator_b != (*outer_iterator_b).end();
           ++inner_iterator_a, ++inner_iterator_b)
        std::ranges::iter_swap(inner_iterator_a, inner_iterator_b);
    assert(std::ranges::equal(vector_a, std::vector<int>{9, 10, 11, 12, 13, 14, 15, 16}));
    assert(std::ranges::equal(vector_b, std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8}));

    // We cannot use `std::ranges::iter_swap((*chunked_a.begin()).begin(), (*++chunked_a.begin()).begin())` here,
    // because `chunk_view.begin()` caches its state when V models only `input_range`,
    // and the second `++chunked_a.begin()` may affect the first `chunked_a.begin()`.
    // More universally, in `chunk_view` we cannot have 2 `inner_iterator` belonged to 1 view but pointing to 2 differenct places,
    // because they both have a `chunk_view* __parent_` member data.
    // Here, we copy the chunk_view via `std::ranges::chunk_view(chunked_a)` and make the 2 `inner_iterator` belonged to 2 differnce views. 
    std::ranges::iter_swap((*chunked_a.begin()).begin(), ++(*std::ranges::chunk_view(chunked_a).begin()).begin());
    assert(std::ranges::equal(vector_a, std::vector<int>{10, 9, 11, 12, 13, 14, 15, 16}));

    std::ranges::iter_swap((*chunked_b.begin()).begin(), (*++++std::ranges::chunk_view(chunked_b).begin()).begin());
    assert(std::ranges::equal(vector_b, std::vector<int>{7, 2, 3, 4, 5, 6, 1, 8}));
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
