//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: c++03, c++11, c++14, c++17, c++20

// <mdspan>

// constexpr bool is_exhaustive() const noexcept;
//
// Returns: required_span_size() == extents().fwd-prod-of-extents(rank_).

#include <array>
#include <cassert>
#include <cstddef>
#include <mdspan>

template <class E>
constexpr void
test_layout_mapping_stride(E ext, std::array<typename E::index_type, E::rank()> strides, bool exhaustive) {
  using M = std::layout_stride::mapping<E>;
  M m(ext, strides);
  assert(m.is_exhaustive() == exhaustive);
}

constexpr bool test() {
  constexpr size_t D = std::dynamic_extent;
  test_layout_mapping_stride(std::extents<int, 0>(), std::array<int, 1>{1}, true);
  test_layout_mapping_stride(std::extents<unsigned, D>(0), std::array<unsigned, 1>{3}, true);
  test_layout_mapping_stride(std::extents<int, 0, 3>(), std::array<int, 2>{6, 2}, true);
  test_layout_mapping_stride(std::extents<int, D, D>(3, 0), std::array<int, 2>{6, 2}, true);
  test_layout_mapping_stride(std::extents<int, D, D>(0, 0), std::array<int, 2>{6, 2}, true);
  test_layout_mapping_stride(
      std::extents<unsigned, D, D, D, D>(3, 3, 0, 3), std::array<unsigned, 4>{3, 1, 27, 9}, true);
  test_layout_mapping_stride(std::extents<int, D, D, D, D>(0, 3, 3, 3), std::array<int, 4>{3, 1, 27, 9}, true);

  // LWG4562
  test_layout_mapping_stride(std::extents<int, 2, 1, 2>(), std::array<int, 3>{1, 5, 2}, true);
  test_layout_mapping_stride(std::extents<int, D, D, D>(2, 1, 2), std::array<int, 3>{1, 5, 2}, true);

  return true;
}

int main(int, char**) {
  test();
  static_assert(test());
  return 0;
}
