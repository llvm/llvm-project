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
//     constexpr range_reference_v<V> inner_iterator::operator*() const;

// In this file we only test "if we have a correct `inner_iterator`, then `inner_iterator::operator*()` does return a correct reference".
// For the tests on "whether the inner_iterator itself is correct`", 
// see files in `../range.chunk.outer.iter/deref.pass.cpp` about `outer_iterator::value_type::begin()`.

#include <cassert>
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

  // Test `constexpr range_reference_v<V> inner_iterator::operator*() const`
  {
    assert(*(*chunked_1_1.begin()).begin() == 1);
    assert(*(*chunked_1_2.begin()).begin() == 1);
    assert(*(*chunked_8_2.begin()).begin() == 1);
    assert(*++(*chunked_8_2.begin()).begin() == 2);
    assert(*(*++chunked_8_2.begin()).begin() == 3);
    assert(*++(*++chunked_8_2.begin()).begin() == 4);
    assert(*(*++++chunked_8_2.begin()).begin() == 5);
    assert(*++(*++++chunked_8_2.begin()).begin() == 6);
    assert(*(*++++++chunked_8_2.begin()).begin() == 7);
    assert(*++(*++++++chunked_8_2.begin()).begin() == 8);
    assert(*(*chunked_8_3.begin()).begin() == 1);
    assert(*++(*chunked_8_3.begin()).begin() == 2);
    assert(*++++(*chunked_8_3.begin()).begin() == 3);
    assert(*(*++chunked_8_3.begin()).begin() == 4);
    assert(*++(*++chunked_8_3.begin()).begin() == 5);
    assert(*++++(*++chunked_8_3.begin()).begin() == 6);
    assert(*(*++++chunked_8_3.begin()).begin() == 7);
    assert(*++(*++++chunked_8_3.begin()).begin() == 8);
    assert(*(*chunked_8_9.begin()).begin() == 1);
    assert(*++(*chunked_8_9.begin()).begin() == 2);
    assert(*++++(*chunked_8_9.begin()).begin() == 3);
    assert(*++++++(*chunked_8_9.begin()).begin() == 4);
    assert(*++++++++(*chunked_8_9.begin()).begin() == 5);
    assert(*++++++++++(*chunked_8_9.begin()).begin() == 6);
    assert(*++++++++++++(*chunked_8_9.begin()).begin() == 7);
    assert(*++++++++++++++(*chunked_8_9.begin()).begin() == 8);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
