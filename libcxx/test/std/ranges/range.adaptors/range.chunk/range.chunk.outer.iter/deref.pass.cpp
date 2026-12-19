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

  std::ranges::chunk_view<
      std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_1_1 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_1.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(cpp17_input_iterator<std::vector<int>::iterator>(vector_1.end()))) |
          std::views::chunk(1);
  std::ranges::chunk_view<
      std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_1_2 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_1.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(cpp17_input_iterator<std::vector<int>::iterator>(vector_1.end()))) |
          std::views::chunk(2);
  std::ranges::chunk_view<
      std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_8_2 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_8.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(cpp17_input_iterator<std::vector<int>::iterator>(vector_8.end()))) |
          std::views::chunk(2);
  std::ranges::chunk_view<
      std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_8_3 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_8.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(cpp17_input_iterator<std::vector<int>::iterator>(vector_8.end()))) |
          std::views::chunk(3);
  std::ranges::chunk_view<
      std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_8_9 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_8.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(cpp17_input_iterator<std::vector<int>::iterator>(vector_8.end()))) |
          std::views::chunk(100);

  // Test `constexpr value_type outer_iterator::operator*() const`
  {
    assert(std::ranges::equal(*chunked_1_1.begin(), std::vector<int>{1}));
    assert(std::ranges::equal(*chunked_1_2.begin(), std::vector<int>{1}));
    assert(std::ranges::equal(*chunked_8_2.begin(), std::vector<int>{1, 2}));
    assert(std::ranges::equal(*chunked_8_3.begin(), std::vector<int>{1, 2, 3}));
    assert(std::ranges::equal(*chunked_8_9.begin(), std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8}));
  }

  // Test `constexpr inner_iterator outer_iterator::value_type::begin() const noexcept`
  {
    // assert( (*chunked_0_1.begin()).begin() == (*chunked_0_1.begin()).end());
    assert(*(*chunked_1_1.begin()).begin() == 1);
    assert(*(*chunked_1_2.begin()).begin() == 1);
    assert(*(*chunked_8_2.begin()).begin() == 1);
    assert(*(*chunked_8_3.begin()).begin() == 1);
    assert(*(*chunked_8_9.begin()).begin() == 1);
  }

  // Test `constexpr default_sentinel_t outer_iterator::value_type::end() const noexcept`
  {
    static_assert(std::same_as<decltype((*chunked_1_1.begin()).end()), std::default_sentinel_t>);
    static_assert(std::same_as<decltype((*chunked_1_2.begin()).end()), std::default_sentinel_t>);
    static_assert(std::same_as<decltype((*chunked_8_2.begin()).end()), std::default_sentinel_t>);
    static_assert(std::same_as<decltype((*chunked_8_3.begin()).end()), std::default_sentinel_t>);
    static_assert(std::same_as<decltype((*chunked_8_9.begin()).end()), std::default_sentinel_t>);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
