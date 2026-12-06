//===-- Memset implementation for riscv -------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LIBC_SRC_STRING_MEMORY_UTILS_RISCV_INLINE_MEMSET_H
#define LIBC_SRC_STRING_MEMORY_UTILS_RISCV_INLINE_MEMSET_H

#include "src/__support/macros/attributes.h" // LIBC_INLINE
#include "src/__support/macros/config.h"     // LIBC_NAMESPACE_DECL
#include "src/__support/macros/properties/architectures.h" // LIBC_TARGET_ARCH_IS_RISCV64
#include "src/__support/macros/properties/cpu_features.h"
#include "src/string/memory_utils/generic/aligned_access.h"
#include "src/string/memory_utils/op_generic.h"
#include "src/string/memory_utils/utils.h" // Ptr, align_to_next_boundary

#include <stddef.h> // size_t

namespace LIBC_NAMESPACE_DECL {

[[maybe_unused]] LIBC_INLINE static void
inline_memset_riscv_fast_misaligned(Ptr dst, uint8_t value, size_t count) {
  using Block16 = generic::Memset<cpp::array<uint64_t, 2>>;
  using Block32 = generic::Memset<cpp::array<uint64_t, 4>>;
  if (count <= Block16::SIZE) {
    if (count == Block16::SIZE)
      return Block16::block(dst, value);
    if (count <= 3) {
      if (count) {
        generic::Memset<uint8_t>::block(dst, value);
        generic::Memset<uint8_t>::block(dst + count / 2, value);
        generic::Memset<uint8_t>::block(dst + (count - 1), value);
      }
      return;
    }
    if (count <= 8)
      return generic::Memset<uint32_t>::head_tail(dst, value, count);
    return generic::Memset<uint64_t>::head_tail(dst, value, count);
  }

  if (count <= 2 * Block16::SIZE)
    return Block16::head_tail(dst, value, count);
  if (count <= 3 * Block32::SIZE) {
    Block32::block(dst, value);
    if (count > 2 * Block32::SIZE)
      Block32::block(dst + Block32::SIZE, value);
    return Block32::tail(dst, value, count);
  }

  using Word = generic::Memset<uint64_t>;
  Word::block(dst, value);
  const size_t offset = distance_to_next_aligned<Word::SIZE>(dst);
  return Block32::loop_and_tail_offset(dst, value, count, offset);
}

LIBC_FLATTEN LIBC_INLINE static void inline_memset_riscv(Ptr dst, uint8_t value,
                                                         size_t count) {
#if defined(LIBC_TARGET_ARCH_IS_RISCV64) &&                                    \
    defined(LIBC_TARGET_CPU_HAS_RISCV_MISALIGNED_FAST)
  return inline_memset_riscv_fast_misaligned(dst, value, count);
#elif defined(LIBC_TARGET_ARCH_IS_RISCV64)
  return inline_memset_aligned_access_64bit(dst, value, count);
#elif defined(LIBC_TARGET_ARCH_IS_RISCV32)
  return inline_memset_aligned_access_32bit(dst, value, count);
#else
#error "Unimplemented"
#endif
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LIBC_SRC_STRING_MEMORY_UTILS_RISCV_INLINE_MEMSET_H
