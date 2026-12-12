//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <ranges>

//   std::views::chunk

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <ranges>
#include <utility>
#include <vector>

constexpr bool test() {
  std::array<int, 8> array                       = {1, 2, 3, 4, 5, 6, 7, 8};
  std::ranges::ref_view<std::array<int, 8>> view = array | std::views::all;

  // Test `views::chunk(view, n)`
  {
    std::same_as<std::ranges::chunk_view<std::ranges::ref_view<std::array<int, 8>>>> decltype(auto) chunked =
        std::views::chunk(view, 2);
    assert(
        std::ranges::equal(chunked, std::vector<std::vector<int>>{{1, 2}, {3, 4}, {5, 6}, {7, 8}}, std::ranges::equal));
    std::same_as<std::ranges::chunk_view<std::ranges::ref_view<std::array<int, 8>>>> decltype(auto) const_chunked =
        std::views::chunk(std::as_const(view), 2);
    assert(std::ranges::equal(
        const_chunked, std::vector<std::vector<int>>{{1, 2}, {3, 4}, {5, 6}, {7, 8}}, std::ranges::equal));
  }

  // Test `views::chunk(n)(range)`
  {
    static_assert(noexcept(std::views::chunk(2)));
    auto adaptor = std::views::chunk(3);
    std::same_as<std::ranges::chunk_view<std::ranges::ref_view<std::array<int, 8>>>> decltype(auto) chunked =
        adaptor(view);
    assert(
        std::ranges::equal(chunked, std::vector<std::vector<int>>{{1, 2, 3}, {4, 5, 6}, {7, 8}}, std::ranges::equal));
    std::same_as<std::ranges::chunk_view<std::ranges::ref_view<std::array<int, 8>>>> decltype(auto) const_chunked =
        adaptor(std::as_const(view));
    assert(std::ranges::equal(
        const_chunked, std::vector<std::vector<int>>{{1, 2, 3}, {4, 5, 6}, {7, 8}}, std::ranges::equal));
  }

  // Test `view | views::chunk`
  {
    std::same_as<std::ranges::chunk_view<std::ranges::ref_view<std::array<int, 8>>>> decltype(auto) chunked =
        view | std::views::chunk(4);
    assert(std::ranges::equal(chunked, std::vector<std::vector<int>>{{1, 2, 3, 4}, {5, 6, 7, 8}}, std::ranges::equal));
    std::same_as<std::ranges::chunk_view<std::ranges::ref_view<std::array<int, 8>>>> decltype(auto) const_chunked =
        std::as_const(view) | std::views::chunk(4);
    assert(std::ranges::equal(
        const_chunked, std::vector<std::vector<int>>{{1, 2, 3, 4}, {5, 6, 7, 8}}, std::ranges::equal));
  }

  // Test `views::chunk | adaptor`
  {
    auto adaptors                          = std::views::chunk(5) | std::views::join;
    std::ranges::input_range auto rejoined = view | adaptors;
    assert(std::ranges::equal(rejoined, view));
    std::ranges::input_range auto const_rejoined = std::as_const(view) | adaptors;
    assert(std::ranges::equal(const_rejoined, view));
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
