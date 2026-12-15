//===-- Memcmp for generic SIMD types -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC_STRING_MEMORY_UTILS_GENERIC_INLINE_MEMCMP_H
#define LLVM_LIBC_SRC_STRING_MEMORY_UTILS_GENERIC_INLINE_MEMCMP_H

#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/CPP/simd.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/math_extras.h"
#include "src/string/memory_utils/utils.h"

#include <stddef.h> // size_t

namespace LIBC_NAMESPACE_DECL {

// Compares VectorSize bytes in each step. Each load is masked to the bytes that
// remain, thus no byte after `count` is read and the pointers do not need an
// alignment. The loop is not expanded, to keep the code small.
template <size_t VectorSize>
[[maybe_unused]] LIBC_INLINE MemcmpReturnType
inline_memcmp_clang_vector(CPtr p1, CPtr p2, size_t count) {
  using Bytes = cpp::simd<uint8_t, VectorSize>;
  using Mask = cpp::simd<bool, VectorSize>;
  cpp::simd<size_t, VectorSize> lanes = cpp::iota<size_t, VectorSize>();
  // Cast to raw address to avoid ub:expr.add.out.of.bounds
  uintptr_t p1_addr = cpp::bit_cast<uintptr_t>(p1);
  uintptr_t p2_addr = cpp::bit_cast<uintptr_t>(p2);
  while (count != 0) {
    Mask active = cpp::simd_cast<bool>(lanes < count);
    Bytes a =
        cpp::load_masked<Bytes>(active, cpp::bit_cast<CPtr>(p1_addr), Bytes{});
    Bytes b =
        cpp::load_masked<Bytes>(active, cpp::bit_cast<CPtr>(p2_addr), Bytes{});
    Mask mismatches = cpp::simd_cast<bool>(a != b) & active;
    if (cpp::any_of(mismatches)) {
      size_t offset = cpp::find_first_set(mismatches);
      return static_cast<int32_t>(cpp::bit_cast<CPtr>(p1_addr)[offset]) -
             static_cast<int32_t>(cpp::bit_cast<CPtr>(p2_addr)[offset]);
    }
    // optimistically increase the address
    p1_addr += VectorSize;
    p2_addr += VectorSize;
    if (sub_overflow(count, VectorSize, count))
      break;
  }
  return MemcmpReturnType::zero();
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC_STRING_MEMORY_UTILS_GENERIC_INLINE_MEMCMP_H
