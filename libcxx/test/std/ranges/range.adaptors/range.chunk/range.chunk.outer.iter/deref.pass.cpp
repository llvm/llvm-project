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
//     constexpr value_type outer_iterator::operator*() const;
//     constexpr inner_iterator outer_iterator::value_type::begin() const noexcept;
//     constexpr default_sentinel_t outer_iterator::value_type::end() const noexcept;

#include <algorithm>
#include <cassert>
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

  // Test `constexpr value_type outer_iterator::operator*() const`
  {
    assert(std::ranges::equal(*chunked_1_1.begin(), std::vector<int>{1}));
    assert(std::ranges::equal(*chunked_1_2.begin(), std::vector<int>{1}));
    assert(std::ranges::equal(*chunked_8_2.begin(), std::vector<int>{1, 2}));
    assert(std::ranges::equal(*++chunked_8_2.begin(), std::vector<int>{3, 4}));
    assert(std::ranges::equal(*++++chunked_8_2.begin(), std::vector<int>{5, 6}));
    assert(std::ranges::equal(*++++++chunked_8_2.begin(), std::vector<int>{7, 8}));
    assert(std::ranges::equal(*chunked_8_3.begin(), std::vector<int>{1, 2, 3}));
    assert(std::ranges::equal(*++chunked_8_3.begin(), std::vector<int>{4, 5, 6}));
    assert(std::ranges::equal(*++++chunked_8_3.begin(), std::vector<int>{7, 8}));
    assert(std::ranges::equal(*chunked_8_9.begin(), std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8}));
  }

  // Test `constexpr inner_iterator outer_iterator::value_type::begin() const noexcept`
  {
    auto value_1_1 = *chunked_1_1.begin();
    auto value_1_2 = *chunked_1_2.begin();
    auto value_8_2 = *chunked_8_2.begin();
    auto value_8_3 = *chunked_8_3.begin();
    auto value_8_9 = *chunked_8_9.begin();

    assert(*(*chunked_1_1.begin()).begin() == 1);
    assert(*(*chunked_1_2.begin()).begin() == 1);
    assert(*(*chunked_8_2.begin()).begin() == 1);
    assert(*(*++chunked_8_2.begin()).begin() == 3);
    assert(*(*++++chunked_8_2.begin()).begin() == 5);
    assert(*(*++++++chunked_8_2.begin()).begin() == 7);
    assert(*(*chunked_8_3.begin()).begin() == 1);
    assert(*(*++chunked_8_3.begin()).begin() == 4);
    assert(*(*++++chunked_8_3.begin()).begin() == 7);
    assert(*(*chunked_8_9.begin()).begin() == 1);

    static_assert(noexcept(value_1_1.begin()));
    static_assert(noexcept(value_1_2.begin()));
    static_assert(noexcept(value_8_2.begin()));
    static_assert(noexcept(value_8_3.begin()));
    static_assert(noexcept(value_8_9.begin()));
  }

  // Test `constexpr default_sentinel_t outer_iterator::value_type::end() const noexcept`
  {
    auto value_1_1 = *chunked_1_1.begin();
    auto value_1_2 = *chunked_1_2.begin();
    auto value_8_2 = *chunked_8_2.begin();
    auto value_8_3 = *chunked_8_3.begin();
    auto value_8_9 = *chunked_8_9.begin();

    static_assert(std::same_as<decltype(value_1_1.end()), std::default_sentinel_t>);
    static_assert(std::same_as<decltype(value_1_2.end()), std::default_sentinel_t>);
    static_assert(std::same_as<decltype(value_8_2.end()), std::default_sentinel_t>);
    static_assert(std::same_as<decltype(value_8_3.end()), std::default_sentinel_t>);
    static_assert(std::same_as<decltype(value_8_9.end()), std::default_sentinel_t>);

    static_assert(noexcept(value_1_1.end()));
    static_assert(noexcept(value_1_2.end()));
    static_assert(noexcept(value_8_2.end()));
    static_assert(noexcept(value_8_3.end()));
    static_assert(noexcept(value_8_9.end()));
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
