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
//     constexpr inner_iterator& operator++();
//     constexpr void operator++(int);

// In this file we only test "if we have a correct `inner_iterator`, then `inner_iterator::operator++(...)` does return a correct iterator".
// For the tests on "whether the inner_iterator itself is correct`", 
// see files in `../range.chunk.outer.iter/deref.pass.cpp` about `outer_iterator::value_type::begin()`.

#include <cassert>
#include <concepts>
#include <iterator>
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

  // Test `constexpr inner_iterator& operator++()`
  {
    static_assert(std::same_as<decltype(++(*chunked_1_1.begin()).begin()), decltype((*chunked_1_1.begin()).begin())&>);
    static_assert(std::same_as<decltype(++(*chunked_1_2.begin()).begin()), decltype((*chunked_1_2.begin()).begin())&>);
    static_assert(std::same_as<decltype(++(*chunked_8_2.begin()).begin()), decltype((*chunked_8_2.begin()).begin())&>);
    static_assert(std::same_as<decltype(++(*chunked_8_3.begin()).begin()), decltype((*chunked_8_3.begin()).begin())&>);
    static_assert(std::same_as<decltype(++(*chunked_8_9.begin()).begin()), decltype((*chunked_8_9.begin()).begin())&>);

    assert(++(*chunked_1_1.begin()).begin() == std::default_sentinel);
    assert(++(*chunked_1_2.begin()).begin() == std::default_sentinel);
    assert(*++(*chunked_8_2.begin()).begin() == 2);
    assert(++++(*chunked_8_2.begin()).begin() == std::default_sentinel);
    assert(*++(*++chunked_8_2.begin()).begin() == 4);
    assert(++++(*++chunked_8_2.begin()).begin() == std::default_sentinel);
    assert(*++(*++++chunked_8_2.begin()).begin() == 6);
    assert(++++(*++++chunked_8_2.begin()).begin() == std::default_sentinel);
    assert(*++(*++++++chunked_8_2.begin()).begin() == 8);
    assert(++++(*++++++chunked_8_2.begin()).begin() == std::default_sentinel);
    assert(*++(*chunked_8_3.begin()).begin() == 2);
    assert(*++++(*chunked_8_3.begin()).begin() == 3);
    assert(++++++(*chunked_8_3.begin()).begin() == std::default_sentinel);
    assert(*++(*++chunked_8_3.begin()).begin() == 5);
    assert(*++++(*++chunked_8_3.begin()).begin() == 6);
    assert(++++++(*++chunked_8_3.begin()).begin() == std::default_sentinel);
    assert(*++(*++++chunked_8_3.begin()).begin() == 8);
    assert(++++(*++++chunked_8_3.begin()).begin() == std::default_sentinel);
    assert(*++(*chunked_8_9.begin()).begin() == 2);
    assert(*++++(*chunked_8_9.begin()).begin() == 3);
    assert(*++++++(*chunked_8_9.begin()).begin() == 4);
    assert(*++++++++(*chunked_8_9.begin()).begin() == 5);
    assert(*++++++++++(*chunked_8_9.begin()).begin() == 6);
    assert(*++++++++++++(*chunked_8_9.begin()).begin() == 7);
    assert(*++++++++++++++(*chunked_8_9.begin()).begin() == 8);
    assert(++++++++++++++++(*chunked_8_9.begin()).begin() == std::default_sentinel);
  }

  // Test `constexpr void operator++(int)`
  {
    auto iterator_1_1 = (*chunked_1_1.begin()).begin();
    auto iterator_1_2 = (*chunked_1_2.begin()).begin();
    auto iterator_8_2 = (*chunked_8_2.begin()).begin();
    auto iterator_8_3 = (*chunked_8_3.begin()).begin();
    auto iterator_8_9 = (*chunked_8_9.begin()).begin();

    static_assert(std::same_as<decltype(iterator_1_1++), void>);
    static_assert(std::same_as<decltype(iterator_1_2++), void>);
    static_assert(std::same_as<decltype(iterator_8_2++), void>);
    static_assert(std::same_as<decltype(iterator_8_3++), void>);
    static_assert(std::same_as<decltype(iterator_8_9++), void>);

    iterator_1_1++;
    assert(iterator_1_1 == std::default_sentinel);
    iterator_1_2++;
    assert(iterator_1_2 == std::default_sentinel);
    iterator_8_2++;
    assert(*iterator_8_2 == 2);
    iterator_8_2++;
    assert(iterator_8_2 == std::default_sentinel);
    iterator_8_3++;
    assert(*iterator_8_3 == 2);
    iterator_8_3++;
    assert(*iterator_8_3 == 3);
    iterator_8_3++;
    assert(iterator_8_3 == std::default_sentinel);
    iterator_8_9++;
    assert(*iterator_8_9 == 2);
    iterator_8_9++;
    assert(*iterator_8_9 == 3);
    iterator_8_9++;
    assert(*iterator_8_9 == 4);
    iterator_8_9++;
    assert(*iterator_8_9 == 5);
    iterator_8_9++;
    assert(*iterator_8_9 == 6);
    iterator_8_9++;
    assert(*iterator_8_9 == 7);
    iterator_8_9++;
    assert(*iterator_8_9 == 8);
    iterator_8_9++;
    assert(iterator_8_9 == std::default_sentinel);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
