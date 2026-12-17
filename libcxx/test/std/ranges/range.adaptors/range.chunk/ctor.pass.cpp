//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <ranges>

//   constexpr explicit chunk_view(_View __base, range_difference_t<_View> __n);

#include <algorithm>
#include <cassert>
#include <ranges>
#include <utility>
#include <vector>

#include "test_iterators.h"

constexpr bool test() {
  // Test `chunk_view(_View, range_difference_t<_View>)` when V models only `input_range`
  {
    std::vector<int> vector = {1, 2, 3, 4, 5, 6, 7, 8};
    std::ranges::chunk_view<
        std::ranges::subrange<cpp17_input_iterator<int*>, sentinel_wrapper<cpp17_input_iterator<int*>>>>
        chunked(std::ranges::subrange<cpp17_input_iterator<int*>, sentinel_wrapper<cpp17_input_iterator<int*>>>(
                    cpp17_input_iterator<int*>(vector.data()),
                    sentinel_wrapper<cpp17_input_iterator<int*>>(
                        cpp17_input_iterator<int*>(vector.data() + vector.size()))),
                3);
    assert(
        std::ranges::equal(chunked, std::vector<std::vector<int>>{{1, 2, 3}, {4, 5, 6}, {7, 8}}, std::ranges::equal));
  }

  // Test `chunk_view(_View, range_difference_t<_View>)` when V models `forward_range`
  {
    std::vector<int> vector = {1, 2, 3, 4, 5, 6, 7, 8};
    std::ranges::chunk_view<std::ranges::ref_view<std::vector<int>>> chunked(
        std::ranges::ref_view<std::vector<int>>(vector), 3);
    assert(
        std::ranges::equal(chunked, std::vector<std::vector<int>>{{1, 2, 3}, {4, 5, 6}, {7, 8}}, std::ranges::equal));
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
