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
//
// template <class Iterator>
// __partitioning_result<Iterator>
// __partition_pow4(Iterator __first,
//                  Iterator __last,
//                  size_t __min_partition_size,
//                  size_t __workers_count)

#include <__pstl/backends/statpart.h>
#include <algorithm>
#include <iterator>
#include <cassert>
#include <optional>
#include <cstddef>
#include <forward_list>
#include <vector>

template <class Container>
void test_partition() {
  auto part_eq = [](const auto& partition, const auto& container, size_t first_pos, size_t last_pos) {
    return partition.__first == std::next(container.begin(), first_pos) &&
           partition.__last == std::next(container.begin(), last_pos);
  };

  { // 0 workers: no parallelism
    Container v(100);
    const auto partitions = std::__pstl::__statpart::__partition(v.begin(), v.end(), 1, 0);
    assert(partitions.__value_ == std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__no_parallelism);
  }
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

template <class Container>
void test_partition_pow4() {
  auto part_eq = [](const auto& partition, const auto& container, size_t first_pos, size_t last_pos) {
    return partition.__first == std::next(container.begin(), first_pos) &&
           partition.__last == std::next(container.begin(), last_pos);
  };

  // Asserts that the partitions are non-empty, no larger than the max partition size, and tile the container.
  auto assert_covers = [](const auto& partitions, const auto& container) {
    auto next = container.begin();
    for (size_t i = 0; i != partitions.__partitions_count(); ++i) {
      const auto [first, last] = partitions.__partition(i);
      assert(first == next);
      assert(first < last && static_cast<size_t>(last - first) <= partitions.__max_partition_size());
      next = last;
    }
    assert(next == container.end());
  };

  { // 0 workers: no parallelism
    Container v(100);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 0);
    assert(partitions.__value_ == std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__no_parallelism);
  }
  { // 1 worker: no parallelism
    Container v(100);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 1);
    assert(partitions.__value_ == std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__no_parallelism);
  }
  { // 0 elements, 8 workers: no partitions
    Container v;
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 8);
    assert(partitions.__value_ == std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__not_enough_elements);
  }
  { // 3 elements, 8 workers: no partitions, since fewer than 4
    Container v(3);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 8);
    assert(partitions.__value_ == std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__not_enough_elements);
  }
  { // 15 elements, min_size=4, 8 workers: no partitions, since only 3 partitions fit
    Container v(15);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 4, 8);
    assert(partitions.__value_ == std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__not_enough_elements);
  }
  { // 4 elements, 8 workers: 4 partitions
    // [0..1), [1..2), [2..3), [3..4)
    Container v(4);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 8);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 4);
    assert(partitions.__value_->__max_partition_size() == 1);
    assert(part_eq(partitions.__value_->__partition(0), v, 0, 1));
    assert(part_eq(partitions.__value_->__partition(1), v, 1, 2));
    assert(part_eq(partitions.__value_->__partition(2), v, 2, 3));
    assert(part_eq(partitions.__value_->__partition(3), v, 3, 4));
  }
  { // 7 elements, 8 workers: 4 partitions, rounded down from 7
    // [0..2), [2..4), [4..6), [6..7)
    Container v(7);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 8);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 4);
    assert(partitions.__value_->__max_partition_size() == 2);
    assert(part_eq(partitions.__value_->__partition(0), v, 0, 2));
    assert(part_eq(partitions.__value_->__partition(1), v, 2, 4));
    assert(part_eq(partitions.__value_->__partition(2), v, 4, 6));
    assert(part_eq(partitions.__value_->__partition(3), v, 6, 7));
  }
  { // 15 elements, 8 workers: 4 partitions, rounded down from 15
    // [0..4), [4..8), [8..12), [12..15)
    Container v(15);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 8);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 4);
    assert(partitions.__value_->__max_partition_size() == 4);
    assert(part_eq(partitions.__value_->__partition(0), v, 0, 4));
    assert(part_eq(partitions.__value_->__partition(1), v, 4, 8));
    assert(part_eq(partitions.__value_->__partition(2), v, 8, 12));
    assert(part_eq(partitions.__value_->__partition(3), v, 12, 15));
  }
  { // 20 elements, 2 workers: 16 partitions
    // [0..2), [2..4), [4..6), [6..8), [8..9), [9..10), ..., [19, 20)
    Container v(20);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 2);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 16);
    assert(partitions.__value_->__max_partition_size() == 2);
    assert(part_eq(partitions.__value_->__partition(0), v, 0, 2));
    assert(part_eq(partitions.__value_->__partition(1), v, 2, 4));
    assert(part_eq(partitions.__value_->__partition(2), v, 4, 6));
    assert(part_eq(partitions.__value_->__partition(3), v, 6, 8));
    for (size_t i = 4; i != 16; ++i)
      assert(part_eq(partitions.__value_->__partition(i), v, i + 4, i + 5));
  }
  { // 20 elements, min_size=2, 2 workers: 4 partitions, rounded down from 10
    // [0..5), [5..10), [10..15), [15..20)
    Container v(20);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 2, 2);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 4);
    assert(partitions.__value_->__max_partition_size() == 5);
    assert(part_eq(partitions.__value_->__partition(0), v, 0, 5));
    assert(part_eq(partitions.__value_->__partition(1), v, 5, 10));
    assert(part_eq(partitions.__value_->__partition(2), v, 10, 15));
    assert(part_eq(partitions.__value_->__partition(3), v, 15, 20));
  }
  { // 1000 elements, 8 workers: 64 partitions, limited by the number of workers
    Container v(1000);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 8);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 64);
    assert(partitions.__value_->__max_partition_size() == 16);
    assert_covers(*partitions.__value_, v);
  }
  { // 1000 elements, 3 workers: 16 partitions, rounded down from 24
    Container v(1000);
    const auto partitions = std::__pstl::__statpart::__partition_pow4(v.begin(), v.end(), 1, 3);
    assert(partitions.__value_ != std::nullopt);
    assert(partitions.__status_ == std::__pstl::__statpart::__partitioning_status::__ok);
    assert(partitions.__value_->__partitions_count() == 16);
    assert(partitions.__value_->__max_partition_size() == 63);
    assert_covers(*partitions.__value_, v);
  }
}

int main(int, char**) {
  test_partition<std::vector<int>>();
  test_partition<std::forward_list<int>>();
  test_partition_pow4<std::vector<int>>();
}
