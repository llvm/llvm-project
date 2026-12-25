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

constexpr bool test() {
  std::vector<int> vector_0  = {};
  std::vector<int> vector_1 = {1};
  std::vector<int> vector_12        = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};

  // Test `chunk_view.size()` when V models `forward_range`
  {
    auto chunked_0_3    = vector_0 | std::views::chunk(3);
    auto chunked_1_3    = vector_1 | std::views::chunk(3);
    auto chunked_12_2   = vector_12 | std::views::chunk(2);
    auto chunked_12_3   = vector_12 | std::views::chunk(3);
    auto chunked_12_5   = vector_12 | std::views::chunk(5);
    auto chunked_12_100 = vector_12 | std::views::chunk(100);
    
    assert(chunked_0_3.size() == 0);
    assert(chunked_1_3.size() == 1);
    assert(chunked_12_2.size() == 6);
    assert(chunked_12_3.size() == 4);
    assert(chunked_12_5.size() == 3);
    assert(chunked_12_100.size() == 1);
  }

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());

  return 0;
}
