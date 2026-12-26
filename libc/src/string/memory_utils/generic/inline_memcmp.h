//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the memcmp implementation for generic SIMD types.
///
///===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STRING_MEMORY_UTILS_GENERIC_INLINE_MEMCMP_H
#define LLVM_LIBC_SRC_STRING_MEMORY_UTILS_GENERIC_INLINE_MEMCMP_H

#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/simd.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/string/memory_utils/utils.h"

#include <stddef.h> // size_t

namespace LIBC_NAMESPACE_DECL {

LIBC_INLINE MemcmpReturnType inline_memcmp_difference_at(CPtr p1, CPtr p2,
                                                         size_t offset) {
  return static_cast<int32_t>(p1[offset]) - static_cast<int32_t>(p2[offset]);
}

// The loads do not read a byte after `count` and the pointers do not need an
// alignment.
[[maybe_unused]] LIBC_INLINE MemcmpReturnType
inline_memcmp_clang_vector(CPtr p1, CPtr p2, size_t count) {
  using Bytes = cpp::simd<uint8_t>;
  using Mask = cpp::simd_mask<uint8_t>;
  constexpr size_t VECTOR_SIZE = cpp::simd_size_v<Bytes>;
  if (count == 0)
    return MemcmpReturnType::zero();
  // The first byte gives the result when it is different or when it is the
  // only byte.
  int32_t first = static_cast<int32_t>(p1[0]) - static_cast<int32_t>(p2[0]);
  if (LIBC_UNLIKELY(first != 0 || count == 1))
    return first;
  if (LIBC_UNLIKELY(count == 2))
    return inline_memcmp_difference_at(p1, p2, 1);
  // More than VECTOR_SIZE bytes remain, thus a full vector is in the buffers.
  if (LIBC_UNLIKELY(count > VECTOR_SIZE)) {
    // Two vectors in each step, with one test for the two.
    while (count > 2 * VECTOR_SIZE) {
      Mask mismatches0 =
          cpp::simd_cast<bool>(cpp::load<Bytes>(p1) != cpp::load<Bytes>(p2));
      Mask mismatches1 =
          cpp::simd_cast<bool>(cpp::load<Bytes>(p1 + VECTOR_SIZE) !=
                               cpp::load<Bytes>(p2 + VECTOR_SIZE));
      if (LIBC_UNLIKELY(cpp::any_of(mismatches0 | mismatches1))) {
        if (cpp::any_of(mismatches0))
          return inline_memcmp_difference_at(p1, p2,
                                             cpp::find_first_set(mismatches0));
        return inline_memcmp_difference_at(p1 + VECTOR_SIZE, p2 + VECTOR_SIZE,
                                           cpp::find_first_set(mismatches1));
      }
      p1 += 2 * VECTOR_SIZE;
      p2 += 2 * VECTOR_SIZE;
      count -= 2 * VECTOR_SIZE;
    }
    while (count > VECTOR_SIZE) {
      Mask mismatches =
          cpp::simd_cast<bool>(cpp::load<Bytes>(p1) != cpp::load<Bytes>(p2));
      if (LIBC_UNLIKELY(cpp::any_of(mismatches)))
        return inline_memcmp_difference_at(p1, p2,
                                           cpp::find_first_set(mismatches));
      p1 += VECTOR_SIZE;
      p2 += VECTOR_SIZE;
      count -= VECTOR_SIZE;
    }
  }
  // The last 1 to VECTOR_SIZE bytes, with masked loads.
  Mask active = cpp::simd_cast<bool>(cpp::iota<size_t, VECTOR_SIZE>() < count);
  Bytes a = cpp::load_masked<Bytes>(active, p1, Bytes{});
  Bytes b = cpp::load_masked<Bytes>(active, p2, Bytes{});
  Mask mismatches = cpp::simd_cast<bool>(a != b) & active;
  if (LIBC_UNLIKELY(cpp::any_of(mismatches)))
    return inline_memcmp_difference_at(p1, p2, cpp::find_first_set(mismatches));
  return MemcmpReturnType::zero();
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STRING_MEMORY_UTILS_GENERIC_INLINE_MEMCMP_H
