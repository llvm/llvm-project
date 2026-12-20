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
//     friend constexpr bool operator==(const outer_iterator& x, default_sentinel_t);

#include <cassert>
#include <iterator>
#include <ranges>
#include <vector>

#include "test_iterators.h"

constexpr bool test() {
  std::vector<int> vector_0 = {};
  std::vector<int> vector_8 = {1, 2, 3, 4, 5, 6, 7, 8};

  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_0_1 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_0.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_0.end()))) |
          std::views::chunk(1);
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
      chunked_8_9 =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_8.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_8.end()))) |
          std::views::chunk(100);

  // Test `friend constexpr bool operator==(const outer_iterator& x, default_sentinel_t)`
  {
    auto iterator_0_1 = chunked_0_1.begin();
    auto iterator_8_2 = chunked_8_2.begin();
    auto iterator_8_9 = chunked_8_9.begin();

    assert(iterator_0_1 == chunked_0_1.end());
    assert(iterator_8_2 != chunked_8_2.end());
    assert(++iterator_8_2 != chunked_8_2.end());
    assert(++iterator_8_2 != chunked_8_2.end());
    assert(++iterator_8_2 != chunked_8_2.end());
    assert(++iterator_8_2 == chunked_8_2.end());
    assert(iterator_8_9 != chunked_8_9.end());
    assert(++iterator_8_9 == chunked_8_9.end());
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
