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
//     friend constexpr difference_type operator-(default_sentinel_t y, const inner_iterator& x)
//       requires sized_sentinel_for<sentinel_t<V>, iterator_t<V>>;
//     friend constexpr difference_type operator-(const inner_iterator& x, default_sentinel_t y)
//       requires sized_sentinel_for<sentinel_t<V>, iterator_t<V>>;

#include <cassert>
#include <concepts>
#include <iterator>
#include <ranges>
#include <vector>

#include "test_iterators.h"

constexpr bool test() {
  std::vector<int> vector_0 = {};
  std::vector<int> vector_1 = {1};
  std::vector<int> vector_8 = {1, 2, 3, 4, 5, 6, 7, 8};

  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_1_1 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_1.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_1.end()))) |
          std::views::chunk(1);
  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_1_2 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_1.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_1.end()))) |
          std::views::chunk(2);
  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_8_2 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_8.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_8.end()))) |
          std::views::chunk(2);
  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_8_3 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_8.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_8.end()))) |
          std::views::chunk(3);
  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_8_9 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_8.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_8.end()))) |
          std::views::chunk(100);

  // Test `friend constexpr difference_type operator-(default_sentinel_t, const inner_iterator& x)`
  {
    static_assert(std::same_as<decltype(std::default_sentinel - (*chunked_1_1.begin()).begin()), std::ranges::range_difference_t<std::vector<int>>>);
    static_assert(std::same_as<decltype(std::default_sentinel - (*chunked_1_2.begin()).begin()), std::ranges::range_difference_t<std::vector<int>>>);
    static_assert(std::same_as<decltype(std::default_sentinel - (*chunked_8_2.begin()).begin()), std::ranges::range_difference_t<std::vector<int>>>);
    static_assert(std::same_as<decltype(std::default_sentinel - (*chunked_8_3.begin()).begin()), std::ranges::range_difference_t<std::vector<int>>>);
    static_assert(std::same_as<decltype(std::default_sentinel - (*chunked_8_9.begin()).begin()), std::ranges::range_difference_t<std::vector<int>>>);

    assert(std::default_sentinel - (*chunked_1_1.begin()).begin() == 1);
    assert(std::default_sentinel - ++(*chunked_1_1.begin()).begin() == 0);
    assert(std::default_sentinel - (*chunked_8_2.begin()).begin() == 2);
    assert(std::default_sentinel - ++(*chunked_8_2.begin()).begin() == 1);
    assert(std::default_sentinel - ++++(*chunked_8_2.begin()).begin() == 0);
    assert(std::default_sentinel - (*++chunked_8_2.begin()).begin() == 2);
    assert(std::default_sentinel - ++(*++chunked_8_2.begin()).begin() == 1);
    assert(std::default_sentinel - ++++(*++chunked_8_2.begin()).begin() == 0);
    assert(std::default_sentinel - (*++++chunked_8_2.begin()).begin() == 2);
    assert(std::default_sentinel - ++(*++++chunked_8_2.begin()).begin() == 1);
    assert(std::default_sentinel - ++++(*++++chunked_8_2.begin()).begin() == 0);
    assert(std::default_sentinel - (*++++++chunked_8_2.begin()).begin() == 2);
    assert(std::default_sentinel - ++(*++++++chunked_8_2.begin()).begin() == 1);
    assert(std::default_sentinel - ++++(*++++++chunked_8_2.begin()).begin() == 0);
    assert(std::default_sentinel - (*chunked_8_3.begin()).begin() == 3);
    assert(std::default_sentinel - ++(*chunked_8_3.begin()).begin() == 2);
    assert(std::default_sentinel - ++++(*chunked_8_3.begin()).begin() == 1);
    assert(std::default_sentinel - ++++++(*chunked_8_3.begin()).begin() == 0);
    assert(std::default_sentinel - (*++chunked_8_3.begin()).begin() == 3);
    assert(std::default_sentinel - ++(*++chunked_8_3.begin()).begin() == 2);
    assert(std::default_sentinel - ++++(*++chunked_8_3.begin()).begin() == 1);
    assert(std::default_sentinel - ++++++(*++chunked_8_3.begin()).begin() == 0);
    assert(std::default_sentinel - (*++++chunked_8_3.begin()).begin() == 2);
    assert(std::default_sentinel - ++(*++++chunked_8_3.begin()).begin() == 1);
    assert(std::default_sentinel - ++++(*++++chunked_8_3.begin()).begin() == 0);
    assert(std::default_sentinel - (*chunked_8_9.begin()).begin() == 8);
    assert(std::default_sentinel - ++(*chunked_8_9.begin()).begin() == 7);
    assert(std::default_sentinel - ++++(*chunked_8_9.begin()).begin() == 6);
    assert(std::default_sentinel - ++++++(*chunked_8_9.begin()).begin() == 5);
    assert(std::default_sentinel - ++++++++(*chunked_8_9.begin()).begin() == 4);
    assert(std::default_sentinel - ++++++++++(*chunked_8_9.begin()).begin() == 3);
    assert(std::default_sentinel - ++++++++++++(*chunked_8_9.begin()).begin() == 2);
    assert(std::default_sentinel - ++++++++++++++(*chunked_8_9.begin()).begin() == 1);
    assert(std::default_sentinel - ++++++++++++++++(*chunked_8_9.begin()).begin() == 0);
  }

  // Test `friend constexpr difference_type operator-(const inner_iterator& x, default_sentinel_t)`
  {
    static_assert(std::same_as<decltype((*chunked_1_1.begin()).begin() - std::default_sentinel), std::ranges::range_difference_t<std::vector<int>>>);
    static_assert(std::same_as<decltype((*chunked_1_2.begin()).begin() - std::default_sentinel), std::ranges::range_difference_t<std::vector<int>>>);
    static_assert(std::same_as<decltype((*chunked_8_2.begin()).begin() - std::default_sentinel), std::ranges::range_difference_t<std::vector<int>>>);
    static_assert(std::same_as<decltype((*chunked_8_3.begin()).begin() - std::default_sentinel), std::ranges::range_difference_t<std::vector<int>>>);
    static_assert(std::same_as<decltype((*chunked_8_9.begin()).begin() - std::default_sentinel), std::ranges::range_difference_t<std::vector<int>>>);

    assert((*chunked_1_1.begin()).begin() - std::default_sentinel == -1);
    assert(++(*chunked_1_1.begin()).begin() - std::default_sentinel == -0);
    assert((*chunked_8_2.begin()).begin() - std::default_sentinel == -2);
    assert(++(*chunked_8_2.begin()).begin() - std::default_sentinel == -1);
    assert(++++(*chunked_8_2.begin()).begin() - std::default_sentinel == -0);
    assert((*++chunked_8_2.begin()).begin() - std::default_sentinel == -2);
    assert(++(*++chunked_8_2.begin()).begin() - std::default_sentinel == -1);
    assert(++++(*++chunked_8_2.begin()).begin() - std::default_sentinel == -0);
    assert((*++++chunked_8_2.begin()).begin() - std::default_sentinel == -2);
    assert(++(*++++chunked_8_2.begin()).begin() - std::default_sentinel == -1);
    assert(++++(*++++chunked_8_2.begin()).begin() - std::default_sentinel == -0);
    assert((*++++++chunked_8_2.begin()).begin() - std::default_sentinel == -2);
    assert(++(*++++++chunked_8_2.begin()).begin() - std::default_sentinel == -1);
    assert(++++(*++++++chunked_8_2.begin()).begin() - std::default_sentinel == -0);
    assert((*chunked_8_3.begin()).begin() - std::default_sentinel == -3);
    assert(++(*chunked_8_3.begin()).begin() - std::default_sentinel == -2);
    assert(++++(*chunked_8_3.begin()).begin() - std::default_sentinel == -1);
    assert(++++++(*chunked_8_3.begin()).begin() - std::default_sentinel == -0);
    assert((*++chunked_8_3.begin()).begin() - std::default_sentinel == -3);
    assert(++(*++chunked_8_3.begin()).begin() - std::default_sentinel == -2);
    assert(++++(*++chunked_8_3.begin()).begin() - std::default_sentinel == -1);
    assert(++++++(*++chunked_8_3.begin()).begin() - std::default_sentinel == -0);
    assert((*++++chunked_8_3.begin()).begin() - std::default_sentinel == -2);
    assert(++(*++++chunked_8_3.begin()).begin() - std::default_sentinel == -1);
    assert(++++(*++++chunked_8_3.begin()).begin() - std::default_sentinel == -0);
    assert((*chunked_8_9.begin()).begin() - std::default_sentinel == -8);
    assert(++(*chunked_8_9.begin()).begin() - std::default_sentinel == -7);
    assert(++++(*chunked_8_9.begin()).begin() - std::default_sentinel == -6);
    assert(++++++(*chunked_8_9.begin()).begin() - std::default_sentinel == -5);
    assert(++++++++(*chunked_8_9.begin()).begin() - std::default_sentinel == -4);
    assert(++++++++++(*chunked_8_9.begin()).begin() - std::default_sentinel == -3);
    assert(++++++++++++(*chunked_8_9.begin()).begin() - std::default_sentinel == -2);
    assert(++++++++++++++(*chunked_8_9.begin()).begin() - std::default_sentinel == -1);
    assert(++++++++++++++++(*chunked_8_9.begin()).begin() - std::default_sentinel == -0);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
