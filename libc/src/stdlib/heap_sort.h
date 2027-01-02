//===-- Implementation of heap sort -----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STDLIB_HEAP_SORT_H
#define LLVM_LIBC_SRC_STDLIB_HEAP_SORT_H

#include "src/__support/CPP/cstddef.h"
#include "src/stdlib/qsort_data.h"

namespace LIBC_NAMESPACE_DECL {
namespace internal {

// A simple in-place heapsort implementation.
// Follow the implementation in https://en.wikipedia.org/wiki/Heapsort.

template <typename A, typename F>
LIBC_INLINE void heap_sort(const A &array, const F &is_less) {
  size_t end = array.len();
  size_t start = end / 2;

  const auto left_child = [](size_t i) -> size_t { return 2 * i + 1; };
  const auto parent = [](size_t i) -> size_t { return (i - 1) / 2; };

  while (end > 1) {
    if (start > 0) {
      // Select the next unheapified element to sift down.
      --start;
    } else {
      // Extract the max element of the heap, moving a leaf to root to be sifted
      // down.
      --end;
      array.swap(0, end);
    }

    // Sift start down the heap.
    size_t cur, left;

    // Find the sift-down path all the way to the leaves.
    for (cur = start; left = left_child(cur), left + 1 < end;)
      cur = is_less(array.get(left), array.get(left + 1)) ? (left + 1) : left;

    // Special case for the last leaf with no sibling.
    if (left < end)
      cur = left;

    // Backtrack to the deepest node not less than start.
    while (cur != start && is_less(array.get(cur), array.get(start)))
      cur = parent(cur);

    // Shift the path up and place start at target.
    size_t target = cur;
    while (cur != start) {
      cur = parent(cur);
      array.swap(cur, target);
    }
  }
}

} // namespace internal
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STDLIB_HEAP_SORT_H
