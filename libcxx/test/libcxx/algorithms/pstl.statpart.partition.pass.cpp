//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <algorithm>

// REQUIRES: std-at-least-c++17
// UNSUPPORTED: libcpp-has-no-incomplete-pstl

// template <class Iterator>
// __partitioning_result<Iterator>
// __partition(Iterator __first,
//             Iterator __last,
//             size_t __min_partition_size,
//             size_t __workers_count)

#include "test_macros.h"

#include <__pstl/backends/statpart.h>
#include <array>
#include <algorithm>
#include <cassert>
#include <deque>
#include <iterator>
#include <numeric>
#include <map>
#include <optional>
#include <cstddef>
#include <forward_list>
#include <vector>
#include <unordered_map>
#if TEST_STD_VER >= 20
#  include <ranges>
#  include <span>
#endif

template <class Container>
void test_partition() {
  auto part_eq = [](const auto& partition, const auto& container, size_t first_pos, size_t last_pos) {
    return partition.__first == std::next(container.begin(), first_pos) &&
           partition.__last == std::next(container.begin(), last_pos);
  };

  { // 1 element, 8 workers: no partitions
    Container v(1);
    const auto partitions = std::__pstl::__statpart::__partition(v.begin(), v.end(), 1, 8);
    assert(partitions.__value_ == std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__not_enough_elements);
  }
  { // 2 elements, 8 workers: 2 partitions
    // [0..1), [1..2)
    Container v(2);
    const auto partitions = std::__pstl::__statpart::__partition(v.begin(), v.end(), 1, 8);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 2);
    assert(part_eq(partitions.__value_->__partition(0), v, 0, 1));
    assert(part_eq(partitions.__value_->__partition(1), v, 1, 2));
  }
  { // 20 elements, 2 workers: 16 partitions
    // [0..2), [2..4), [4..6), [6..8), [8..9), [9..10), ..., [19, 20)
    Container v(20);
    const auto partitions = std::__pstl::__statpart::__partition(v.begin(), v.end(), 1, 2);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 16);
    assert(part_eq(partitions.__value_->__partition(0), v, 0, 2));
    assert(part_eq(partitions.__value_->__partition(1), v, 2, 4));
    assert(part_eq(partitions.__value_->__partition(2), v, 4, 6));
    assert(part_eq(partitions.__value_->__partition(3), v, 6, 8));
    assert(part_eq(partitions.__value_->__partition(4), v, 8, 9));
    assert(part_eq(partitions.__value_->__partition(5), v, 9, 10));
    assert(part_eq(partitions.__value_->__partition(6), v, 10, 11));
    assert(part_eq(partitions.__value_->__partition(7), v, 11, 12));
    assert(part_eq(partitions.__value_->__partition(8), v, 12, 13));
    assert(part_eq(partitions.__value_->__partition(9), v, 13, 14));
    assert(part_eq(partitions.__value_->__partition(10), v, 14, 15));
    assert(part_eq(partitions.__value_->__partition(11), v, 15, 16));
    assert(part_eq(partitions.__value_->__partition(12), v, 16, 17));
    assert(part_eq(partitions.__value_->__partition(13), v, 17, 18));
    assert(part_eq(partitions.__value_->__partition(14), v, 18, 19));
    assert(part_eq(partitions.__value_->__partition(15), v, 19, 20));
  }
  { // 20 elements, min_size=2, 2 workers: 10 partitions
    // [0..2), [2..4), [4..6), ..., [18, 20)
    Container v(20);
    const auto partitions = std::__pstl::__statpart::__partition(v.begin(), v.end(), 2, 2);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 10);
    assert(part_eq(partitions.__value_->__partition(0), v, 0, 2));
    assert(part_eq(partitions.__value_->__partition(1), v, 2, 4));
    assert(part_eq(partitions.__value_->__partition(2), v, 4, 6));
    assert(part_eq(partitions.__value_->__partition(3), v, 6, 8));
    assert(part_eq(partitions.__value_->__partition(4), v, 8, 10));
    assert(part_eq(partitions.__value_->__partition(5), v, 10, 12));
    assert(part_eq(partitions.__value_->__partition(6), v, 12, 14));
    assert(part_eq(partitions.__value_->__partition(7), v, 14, 16));
    assert(part_eq(partitions.__value_->__partition(8), v, 16, 18));
    assert(part_eq(partitions.__value_->__partition(9), v, 18, 20));
  }
  { // 20 elements, min_size=3, 2 workers: 6 partitions
    // [0..4), [4..8), [8..11), [11..14), [14..17), [17..20)
    Container v(20);
    const auto partitions = std::__pstl::__statpart::__partition(v.begin(), v.end(), 3, 2);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 6);
    assert(part_eq(partitions.__value_->__partition(0), v, 0, 4));
    assert(part_eq(partitions.__value_->__partition(1), v, 4, 8));
    assert(part_eq(partitions.__value_->__partition(2), v, 8, 11));
    assert(part_eq(partitions.__value_->__partition(3), v, 11, 14));
    assert(part_eq(partitions.__value_->__partition(4), v, 14, 17));
    assert(part_eq(partitions.__value_->__partition(5), v, 17, 20));
  }
}

template <class It>
constexpr bool is_random_iterator_partition_v = std::is_same_v<
    std::remove_reference_t<
        decltype(*std::__pstl::__statpart::__partition(std::declval<It>(), std::declval<It>()).__value_)>,
    std::__pstl::__statpart::__iterator_partitions<It, true>>;

int main(int, char**) {
  test_partition<std::vector<int>>();
  test_partition<std::forward_list<int>>();

  // Check that the partition type falls back to forward iterators, malloc and linear traversal only when necessary.
  static_assert(is_random_iterator_partition_v<int*>);
  static_assert(is_random_iterator_partition_v<std::array<int, 10>::iterator>);
  static_assert(is_random_iterator_partition_v<std::vector<int>::iterator>);
  static_assert(is_random_iterator_partition_v<std::deque<int>::iterator>);
#if TEST_STD_VER >= 20
  static_assert(is_random_iterator_partition_v<std::span<int>::iterator>);
  static_assert(is_random_iterator_partition_v<std::ranges::iterator_t<std::ranges::iota_view<int, int>>>);
#endif
  static_assert(!is_random_iterator_partition_v<std::forward_list<int>::iterator>);
  static_assert(!is_random_iterator_partition_v<std::map<int, int>::iterator>);
  static_assert(!is_random_iterator_partition_v<std::unordered_map<int, int>::iterator>);
}
