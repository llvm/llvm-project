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
//     constexpr default_sentinel_t end();

//   V models forward_range:
//     constexpr auto end() requires (!__simple_view<V>);
//     constexpr auto end() const requires forward_range<const V>;

#include <algorithm>
#include <cassert>
#include <concepts>
#include <iterator>
#include <ranges>
#include <utility>
#include <vector>

#include "test_iterators.h"
#include "test_range.h"

// In this file we only test "whether the `chunk_view.end()` does return an sentinel and has a correct type".
// For the tests on "whether the `chunk_view.end()` points to the correct place",
// see files `libcxx/test/std/ranges/range.adaptors/range.chunk/range.chunk.(iter|inner.iter|outer.iter)/compare.*`.

constexpr bool test() {
  std::vector<int> vector = {1, 2, 3, 4, 5, 6, 7, 8};

  // Test `chunk_view.end()` when V models only input_range
  {
    std::ranges::chunk_view<
        std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sentinel_wrapper<cpp17_input_iterator<std::vector<int>::iterator>>>>
        chunked =
            std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>, sentinel_wrapper<cpp17_input_iterator<std::vector<int>::iterator>>>(
                cpp17_input_iterator<std::vector<int>::iterator>(vector.begin()),
                sentinel_wrapper<cpp17_input_iterator<std::vector<int>::iterator>>(
                    cpp17_input_iterator<std::vector<int>::iterator>(vector.end()))) |
            std::views::chunk(3);
    std::ranges::chunk_view<
        std::ranges::subrange<cpp17_input_iterator<std::vector<int>::const_iterator>, sentinel_wrapper<cpp17_input_iterator<std::vector<int>::const_iterator>>>>
        const_chunked =
            std::ranges::subrange<cpp17_input_iterator<std::vector<int>::const_iterator>, sentinel_wrapper<cpp17_input_iterator<std::vector<int>::const_iterator>>>(
                cpp17_input_iterator<std::vector<int>::const_iterator>(std::as_const(vector).begin()),
                sentinel_wrapper<cpp17_input_iterator<std::vector<int>::const_iterator>>(
                    cpp17_input_iterator<std::vector<int>::const_iterator>(std::as_const(vector).end()))) |
            std::views::chunk(3);

    static_assert(noexcept(chunked.end()));
    static_assert(noexcept(const_chunked.end()));
    std::same_as<std::default_sentinel_t> decltype(auto) it [[maybe_unused]]       = chunked.end();
    std::same_as<std::default_sentinel_t> decltype(auto) const_it [[maybe_unused]] = const_chunked.end();
  }

  // Test `chunk_view.end()` when V models forward_range
  {
    std::ranges::chunk_view<std::ranges::ref_view<std::vector<int>>> chunked = vector | std::views::chunk(3);
    std::ranges::chunk_view<std::ranges::ref_view<const std::vector<int>>> const_chunked =
        std::as_const(vector) | std::views::chunk(3);

    /*std::ranges::chunk_view::__iterator<false>*/ std::forward_iterator auto it [[maybe_unused]] = chunked.end();
    /*std::ranges::chunk_view::__iterator<true>*/ std::forward_iterator auto const_it [[maybe_unused]] =
        const_chunked.end();
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
