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
//     constexpr outer_iterator& operator++();
//     constexpr void operator++(int);

#include <algorithm>
#include <cassert>
#include <concepts>
#include <ranges>
#include <vector>

#include "test_iterators.h"

constexpr bool test() {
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

  // Test `constexpr outer_iterator& operator++();`
  {
    static_assert(std::same_as<decltype(++chunked_1_1.begin()), decltype(chunked_1_1.begin())&>);
    static_assert(std::same_as<decltype(++chunked_1_2.begin()), decltype(chunked_1_2.begin())&>);
    static_assert(std::same_as<decltype(++chunked_8_2.begin()), decltype(chunked_8_2.begin())&>);
    static_assert(std::same_as<decltype(++chunked_8_3.begin()), decltype(chunked_8_3.begin())&>);
    static_assert(std::same_as<decltype(++chunked_8_9.begin()), decltype(chunked_8_9.begin())&>);

    assert(++chunked_1_1.begin() == chunked_1_1.end());
    assert(++chunked_1_2.begin() == chunked_1_2.end());
    assert(std::ranges::equal(*++chunked_8_2.begin(), std::vector<int>{3, 4}));
    assert(std::ranges::equal(*++++chunked_8_2.begin(), std::vector<int>{5, 6}));
    assert(std::ranges::equal(*++++++chunked_8_2.begin(), std::vector<int>{7, 8}));
    assert(++++++++chunked_8_2.begin() == chunked_8_2.end());
    assert(std::ranges::equal(*++chunked_8_3.begin(), std::vector<int>{4, 5, 6}));
    assert(std::ranges::equal(*++++chunked_8_3.begin(), std::vector<int>{7, 8}));
    assert(++++++chunked_8_3.begin() == chunked_8_3.end());
    assert(++chunked_8_9.begin() == chunked_8_9.end());
  }

  // Test `constexpr void operator++(int);`
  {
    auto iterator_1_1 = chunked_1_1.begin();
    auto iterator_1_2 = chunked_1_2.begin();
    auto iterator_8_2 = chunked_8_2.begin();
    auto iterator_8_3 = chunked_8_3.begin();
    auto iterator_8_9 = chunked_8_9.begin();

    static_assert(std::same_as<decltype(iterator_1_1++), void>);
    static_assert(std::same_as<decltype(iterator_1_2++), void>);
    static_assert(std::same_as<decltype(iterator_8_2++), void>);
    static_assert(std::same_as<decltype(iterator_8_3++), void>);
    static_assert(std::same_as<decltype(iterator_8_9++), void>);

    iterator_1_1++;
    assert(iterator_1_1 == chunked_1_1.end());
    iterator_1_2++;
    assert(iterator_1_2 == chunked_1_2.end());
    iterator_8_2++;
    assert(std::ranges::equal(*iterator_8_2, std::vector<int>{3, 4}));
    iterator_8_2++;
    assert(std::ranges::equal(*iterator_8_2, std::vector<int>{5, 6}));
    iterator_8_2++;
    assert(std::ranges::equal(*iterator_8_2, std::vector<int>{7, 8}));
    iterator_8_2++;
    assert(iterator_8_2 == chunked_8_2.end());
    iterator_8_3++;
    assert(std::ranges::equal(*iterator_8_3, std::vector<int>{4, 5, 6}));
    iterator_8_3++;
    assert(std::ranges::equal(*iterator_8_3, std::vector<int>{7, 8}));
    iterator_8_3++;
    assert(iterator_8_3 == chunked_8_3.end());
    iterator_8_9++;
    assert(iterator_8_9 == chunked_8_9.end());
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
