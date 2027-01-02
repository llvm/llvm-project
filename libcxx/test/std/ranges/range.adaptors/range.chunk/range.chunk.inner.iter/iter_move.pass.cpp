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
//     friend constexpr range_rvalue_reference_t<V> iter_move(const inner_iterator& i)
//       noexcept(noexcept(ranges::iter_move(i.parent_->current_.value())));

#include <cassert>
#include <concepts>
#include <ranges>
#include <vector>

#include "test_iterators.h"

constexpr bool test() {
  std::vector<int> vector_a = {1, 2, 3, 4, 5, 6, 7, 8};

  std::ranges::chunk_view< std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                                 sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>>
      chunked_a =
          std::ranges::subrange<cpp17_input_iterator<std::vector<int>::iterator>,
                                sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>>(
              cpp17_input_iterator<std::vector<int>::iterator>(vector_a.begin()),
              sized_sentinel<cpp17_input_iterator<std::vector<int>::iterator>>(
                  cpp17_input_iterator<std::vector<int>::iterator>(vector_a.end()))) |
          std::views::chunk(3);

  // Test `friend constexpr range_rvalue_reference_t<V> iter_move(const inner_iterator&)`
  {
    static_assert(std::same_as<decltype(std::ranges::iter_move((*chunked_a.begin()).begin())), int&&>);
    static_assert(std::same_as<decltype(std::ranges::iter_move(++(*chunked_a.begin()).begin())), int&&>);
    static_assert(std::same_as<decltype(std::ranges::iter_move(++++(*chunked_a.begin()).begin())), int&&>);
    static_assert(std::same_as<decltype(std::ranges::iter_move((*++chunked_a.begin()).begin())), int&&>);
    static_assert(std::same_as<decltype(std::ranges::iter_move(++(*++chunked_a.begin()).begin())), int&&>);
    static_assert(std::same_as<decltype(std::ranges::iter_move(++++(*++chunked_a.begin()).begin())), int&&>);
    static_assert(std::same_as<decltype(std::ranges::iter_move((*++++chunked_a.begin()).begin())), int&&>);
    static_assert(std::same_as<decltype(std::ranges::iter_move(++(*++++chunked_a.begin()).begin())), int&&>);

    assert(std::ranges::iter_move((*chunked_a.begin()).begin()) == 1);
    assert(std::ranges::iter_move(++(*chunked_a.begin()).begin()) == 2);
    assert(std::ranges::iter_move(++++(*chunked_a.begin()).begin()) == 3);
    assert(std::ranges::iter_move((*++chunked_a.begin()).begin()) == 4);
    assert(std::ranges::iter_move(++(*++chunked_a.begin()).begin()) == 5);
    assert(std::ranges::iter_move(++++(*++chunked_a.begin()).begin()) == 6);
    assert(std::ranges::iter_move((*++++chunked_a.begin()).begin()) == 7);
    assert(std::ranges::iter_move(++(*++++chunked_a.begin()).begin()) == 8);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
