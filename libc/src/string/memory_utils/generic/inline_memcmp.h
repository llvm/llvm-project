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
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/math_extras.h"
#include "src/string/memory_utils/utils.h"

#include <stddef.h> // size_t

#if defined(LIBC_TARGET_CPU_HAS_MVE)
#include <arm_mve.h>
#endif

namespace LIBC_NAMESPACE_DECL {

// Returns a bitmask of the lanes where the first min(count, VectorSize) bytes
// at p1 and p2 are different. The loads are masked, thus no byte after `count`
// is read and the pointers do not need an alignment.
template <size_t VectorSize>
LIBC_INLINE cpp::simd_bitmask<uint8_t, VectorSize>
mismatch_bitmask_clang_vector(CPtr p1, CPtr p2, size_t count) {
#if defined(LIBC_TARGET_CPU_HAS_MVE)
  // The conversion from a vector of bool to an integer adds instructions on
  // MVE. The intrinsics give the predicate as an integer directly.
  if constexpr (VectorSize == 16) {
    mve_pred16_t active = vctp8q(count);
    uint8x16_t a = vldrbq_z_u8(reinterpret_cast<const uint8_t *>(p1), active);
    uint8x16_t b = vldrbq_z_u8(reinterpret_cast<const uint8_t *>(p2), active);
    return vcmpneq_m_u8(a, b, active);
  }
#endif
  using Bytes = cpp::simd<uint8_t, VectorSize>;
  using Mask = cpp::simd<bool, VectorSize>;
  Mask active = cpp::simd_cast<bool>(cpp::iota<size_t, VectorSize>() < count);
  Bytes a = cpp::load_masked<Bytes>(active, p1, Bytes{});
  Bytes b = cpp::load_masked<Bytes>(active, p2, Bytes{});
  return cpp::to_bitmask(cpp::simd_cast<bool>(a != b) & active);
}

// Compares VectorSize bytes in each step. The loop is not expanded, to keep the
// code small.
template <size_t VectorSize>
[[maybe_unused]] LIBC_INLINE MemcmpReturnType
inline_memcmp_clang_vector(CPtr p1, CPtr p2, size_t count) {
  // Cast to raw address to avoid ub:expr.add.out.of.bounds
  uintptr_t p1_addr = cpp::bit_cast<uintptr_t>(p1);
  uintptr_t p2_addr = cpp::bit_cast<uintptr_t>(p2);
  while (count != 0) {
    auto mismatches = mismatch_bitmask_clang_vector<VectorSize>(
        cpp::bit_cast<CPtr>(p1_addr), cpp::bit_cast<CPtr>(p2_addr), count);
    if (mismatches != 0) {
      size_t offset = static_cast<size_t>(__builtin_ctzg(mismatches));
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
