//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <ranges>

//   constexpr auto size() requires sized_range<_View>;
//   constexpr auto size() const requires sized_range<const _View>;

#include <cassert>
#include <ranges>
#include <vector>

#include "test_iterators.h"

constexpr bool test() {
  std::vector<int> vector        = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  std::vector<int> empty_vector  = {};
  std::vector<int> single_vector = {1};

  // Test `chunk_view.size()` is well-formed when V models only `input_range`
  {
    static_assert(std::ranges::sized_range<std::ranges::chunk_view<
                      std::ranges::subrange<cpp17_input_iterator<int*>, sized_sentinel<cpp17_input_iterator<int*>>>>>);
    static_assert(!std::ranges::sized_range<const std::ranges::chunk_view<
                      std::ranges::subrange<cpp17_input_iterator<int*>, sized_sentinel<cpp17_input_iterator<int*>>>>>);
  }

  // Test `chunk_view.size()` is well-formed when V models `forward_range`
  {
    static_assert(std::ranges::sized_range<std::ranges::chunk_view<std::ranges::ref_view<std::vector<int>>>>);
    static_assert(std::ranges::sized_range<const std::ranges::chunk_view<std::ranges::ref_view<std::vector<int>>>>);
  }

  // Test `chunk_view.size()` returns a correct value then the range is fully divisible
  {
    auto chunked = vector | std::views::chunk(3);
    assert(chunked.size() == 4);
  }

  // Test `chunk_view.size()` returns a correct value when the range is not fully divisible
  {
    auto chunked = vector | std::views::chunk(5);
    assert(chunked.size() == 3);
  }

  // Test `chunk_view.size()` when the range is empty
  {
    auto chunked = empty_vector | std::views::chunk(3);
    assert(chunked.size() == 0);
  }

  // Test `chunk_view.size()` when the range is single
  {
    auto chunked = single_vector | std::views::chunk(3);
    assert(chunked.size() == 1);
  }

  // Test `chunk_view.size()` when the range is smaller than chunk
  {
    auto chunked = vector | std::views::chunk(100);
    assert(chunked.size() == 1);
  }

  // Test `chunk_view.size()` when the range is larger than chunk
  {
    auto chunked = vector | std::views::chunk(2);
    assert(chunked.size() == 6);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
