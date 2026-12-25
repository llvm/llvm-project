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
//     constexpr const iterator_t<V>& base() const&;

#include <cassert>
#include <ranges>
#include <vector>

#include "test_iterators.h"

constexpr bool test() {
  std::vector<int> vector        = {1, 2, 3, 4, 5, 6, 7, 8};
  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector.end()))) |
          std::views::chunk(3);

    // Test `constexpr const iterator_t<V>& base() const&`
    {
      assert((*chunked.begin()).begin().base() == cpp17_input_iterator(vector.begin()));
      assert((++(*chunked.begin()).begin()).base() == cpp17_input_iterator(vector.begin() + 1));
      assert((*++chunked.begin()).begin().base() == cpp17_input_iterator(vector.begin() + 3));
    }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
