//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++23

// <ranges>

//   constexpr V base() const& requires copy_constructible<V>;
//   constexpr V base() &&;

#include <array>
#include <cassert>
#include <concepts>
#include <memory>
#include <ranges>
#include <utility>

template <class View>
concept __can_call_base = requires(View view) { view.base(); };

constexpr bool test() {
  std::array<int, 8> array                                                   = {1, 2, 3, 4, 5, 6, 7, 8};
  std::ranges::chunk_view<std::ranges::ref_view<std::array<int, 8>>> chunked = array | std::views::chunk(3);
  std::ranges::chunk_view<std::ranges::ref_view<const std::array<int, 8>>> const_chunked =
      std::as_const(array) | std::views::chunk(3);
  std::ranges::chunk_view<std::ranges::owning_view<std::array<int, 8>>> moveonly_chunked =
      std::move(array) | std::views::chunk(3);

  // Test `chunk_view.base() const& requires copy_constructible<_View>`
  {
    std::same_as<std::ranges::ref_view<std::array<int, 8>>> decltype(auto) base = chunked.base();
    assert(std::addressof(base.base()) == std::addressof(array));

    std::same_as<std::ranges::ref_view<const std::array<int, 8>>> decltype(auto) const_base = const_chunked.base();
    assert(std::addressof(const_base.base()) == std::addressof(array));

    static_assert(!__can_call_base<std::ranges::chunk_view<std::ranges::owning_view<std::array<int, 8>>>>);
  }

  // Test `chunk_view.base() &&`
  {
    std::same_as<std::ranges::ref_view<std::array<int, 8>>> decltype(auto) moved_base = std::move(chunked).base();
    assert(std::addressof(moved_base.base()) == std::addressof(array));

    std::same_as<std::ranges::ref_view<const std::array<int, 8>>> decltype(auto) const_moved_base =
        std::move(const_chunked).base();
    assert(std::addressof(const_moved_base.base()) == std::addressof(array));

    std::same_as<std::ranges::owning_view<std::array<int, 8>>> decltype(auto) moveonly_moved_base =
        std::move(moveonly_chunked).base();
    assert(
        std::addressof(moveonly_moved_base.base()) !=
        std::addressof(
            array)); // Here `std::move(moveonly_chunked).base()` carries the `std::array` inside it and changed its address.
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
