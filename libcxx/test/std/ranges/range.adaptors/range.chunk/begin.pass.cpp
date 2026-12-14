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
//     constexpr __outer_iterator begin();

//   V models forward_range:
//     constexpr auto begin() requires (!__simple_view<V>);
//     constexpr auto begin() const requires forward_range<const V>;

#include <cassert>
#include <iterator>
#include <ranges>
#include <utility>
#include <vector>

#include "test_iterators.h"
#include "test_range.h"

// In this file we only test the `chunk_view.begin()` does return an iterator and has a correct type.
// For the tests on "whether the `*chunk_view.begin()` has correct data inside it",
// see files `libcxx/test/std/ranges/range.adaptors/range.chunk/range.chunk.(iter|inner.iter|outer.iter)/deref.*`.

constexpr bool test() {
  std::vector<int> vector = {1, 2, 3, 4, 5, 6, 7, 8};

  // Test `chunk_view.begin()` when V models only input_range
  {
    std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                   sentinel_wrapper<cpp17_input_iterator<std::vector<int>::iterator>>>>
        chunked =
            std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                  sentinel_wrapper<cpp17_input_iterator<std::vector<int>::iterator>>>(
                cpp17_input_iterator<std::vector<int>::iterator>(vector.begin()),
                sentinel_wrapper<cpp17_input_iterator<std::vector<int>::iterator>>(
                    cpp17_input_iterator<std::vector<int>::iterator>(vector.end()))) |
            std::views::chunk(3);
    std::ranges::chunk_view<
        std::ranges::subrange<cpp17_input_iterator<std::vector<int>::const_iterator>,
                              sentinel_wrapper<cpp17_input_iterator<std::vector<int>::const_iterator>>>>
        const_chunked =
            std::ranges::subrange<cpp17_input_iterator<std::vector<int>::const_iterator>,
                                  sentinel_wrapper<cpp17_input_iterator<std::vector<int>::const_iterator>>>(
                cpp17_input_iterator<std::vector<int>::const_iterator>(std::as_const(vector).begin()),
                sentinel_wrapper<cpp17_input_iterator<std::vector<int>::const_iterator>>(
                    cpp17_input_iterator<std::vector<int>::const_iterator>(std::as_const(vector).end()))) |
            std::views::chunk(3);

    /*std::ranges::chunk_view::__outer_iterator*/ std::input_iterator auto it [[maybe_unused]] = chunked.begin();
    /*std::ranges::chunk_view::__outer_iterator*/ std::input_iterator auto const_it [[maybe_unused]] =
        const_chunked.begin();
  }

  // Test `chunk_view.begin()` when V models forward_range
  {
    std::ranges::chunk_view<std::ranges::ref_view<std::vector<int>>> chunked = vector | std::views::chunk(3);
    std::ranges::chunk_view<std::ranges::ref_view<const std::vector<int>>> const_chunked =
        std::as_const(vector) | std::views::chunk(3);

    /*std::ranges::chunk_view::__iterator<false>*/ std::forward_iterator auto it [[maybe_unused]] = chunked.begin();
    /*std::ranges::chunk_view::__iterator<true>*/ std::forward_iterator auto const_it [[maybe_unused]] =
        const_chunked.begin();
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
