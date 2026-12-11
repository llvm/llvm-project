//===-- Memset implementation for riscv -------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LIBC_SRC_STRING_MEMORY_UTILS_RISCV_INLINE_MEMSET_H
#define LIBC_SRC_STRING_MEMORY_UTILS_RISCV_INLINE_MEMSET_H

#include "src/__support/CPP/type_traits.h"   // cpp::conditional_t
#include "src/__support/macros/attributes.h" // LIBC_INLINE
#include "src/__support/macros/config.h"     // LIBC_NAMESPACE_DECL
#include "src/__support/macros/properties/architectures.h" // LIBC_TARGET_ARCH_IS_RISCV64
#include "src/__support/macros/properties/cpu_features.h"
#include "src/string/memory_utils/generic/aligned_access.h"
#include "src/string/memory_utils/op_generic.h"
#include "src/string/memory_utils/op_riscv.h"
#include "src/string/memory_utils/utils.h" // Ptr, align_to_next_boundary

#include <stddef.h> // size_t

#ifndef LIBC_COPT_MEMSET_RISCV_USE_STRIPMINING
#define LIBC_COPT_MEMSET_RISCV_USE_STRIPMINING 1
#endif

namespace LIBC_NAMESPACE_DECL {

#ifdef LIBC_TARGET_CPU_HAS_RISCV_RVV
LIBC_INLINE void inline_memset_rvv_zvl(Ptr dst, uint8_t value, size_t count) {
  namespace rvv = riscv::rvv;
  constexpr size_t WIDTH = rvv::kZvlBytes;
  constexpr size_t LOOP_SIZE = 64;
  const auto bytes = rvv::splat_zvl(value);

  const auto tail = dst + (count - WIDTH);
  rvv::store_zvl(dst, bytes);
  rvv::store_zvl(tail, bytes);
  align_to_next_boundary<WIDTH>(dst, count);
  while (count >= LOOP_SIZE) {
    for (size_t i = 0; i < LOOP_SIZE; i += WIDTH)
      rvv::store_zvl(dst + i, bytes);
    dst += LOOP_SIZE;
    count -= LOOP_SIZE;
  }
  while (count >= WIDTH) {
    rvv::store_zvl(dst, bytes);
    dst += WIDTH;
    count -= WIDTH;
  }
}
#endif // LIBC_TARGET_CPU_HAS_RISCV_RVV

#if defined(LIBC_TARGET_ARCH_IS_RISCV64) &&                                    \
    defined(LIBC_TARGET_CPU_HAS_RISCV_RVV)
template <size_t WIDTH>
LIBC_INLINE void inline_memset_rvv_narrow_then_wide(Ptr dst, uint8_t value,
                                                    size_t count) {
  namespace rvv = riscv::rvv;
  if (!count)
    return;

  // Leave a multiple of WIDTH after the masked head.
  const size_t remaining = (count - 1) & ~(WIDTH - 1);
  const size_t head = count - remaining;
  const auto narrow = rvv::splat<2>(value, WIDTH);
  rvv::store_variable_length_masked<WIDTH>(dst, narrow, head);
  if (!remaining)
    return;
  dst += head;

  // Finish short fills with m2 before setting up the m8 loop.
  count = remaining;
  for (unsigned i = 0; i < 2; ++i) {
    rvv::store(dst, narrow, WIDTH);
    dst += WIDTH;
    count -= WIDTH;
    if (!count)
      return;
  }

  // Align the first m8 store within the last completed m2 strip.
  const size_t overlap = distance_to_align_down<32>(dst);
  dst -= overlap;
  count += overlap;
  const size_t step = rvv::vsetvlmax_e8<8>();
  const auto wide = rvv::splat<8>(value, step);
  while (count > step) {
    rvv::store(dst, wide, step);
    dst += step;
    count -= step;
  }
  rvv::store(dst, wide, count);
}

LIBC_INLINE void inline_memset_rvv_variable_length(Ptr dst, uint8_t value,
                                                   size_t count) {
  if constexpr (riscv::rvv::kZvlBytes < 32) {
    if (riscv::rvv::vsetvlmax_e8<2>() < 64)
      return inline_memset_rvv_narrow_then_wide<32>(dst, value, count);
  }
  inline_memset_rvv_narrow_then_wide<64>(dst, value, count);
}
#endif // LIBC_TARGET_ARCH_IS_RISCV64 && LIBC_TARGET_CPU_HAS_RISCV_RVV

[[maybe_unused]] LIBC_INLINE static void
inline_memset_riscv_fast_misaligned(Ptr dst, uint8_t value, size_t count) {
#ifdef LIBC_TARGET_CPU_HAS_RISCV_RVV
  using Block16 = generic::Memset<generic_v128>;
  using Block32 = generic::Memset<cpp::conditional_t<
      riscv::rvv::kZvlBytes == 32, generic_v256, cpp::array<generic_v128, 2>>>;
#else
  using Block16 = generic::Memset<cpp::array<uint64_t, 2>>;
  using Block32 = generic::Memset<cpp::array<uint64_t, 4>>;
#endif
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

#ifdef LIBC_TARGET_CPU_HAS_RISCV_RVV
  return inline_memset_rvv_zvl(dst, value, count);
#else
  using Word = generic::Memset<uint64_t>;
  Word::block(dst, value);
  const size_t offset = distance_to_next_aligned<Word::SIZE>(dst);
  return Block32::loop_and_tail_offset(dst, value, count, offset);
#endif
}

LIBC_FLATTEN LIBC_INLINE static void inline_memset_riscv(Ptr dst, uint8_t value,
                                                         size_t count) {
#if defined(LIBC_TARGET_ARCH_IS_RISCV64)
#if defined(LIBC_TARGET_CPU_HAS_RISCV_RVV) &&                                  \
    LIBC_COPT_MEMSET_RISCV_USE_STRIPMINING
  return inline_memset_rvv_variable_length(dst, value, count);
#elif defined(LIBC_TARGET_CPU_HAS_RISCV_MISALIGNED_FAST)
  return inline_memset_riscv_fast_misaligned(dst, value, count);
#else
  return inline_memset_aligned_access_64bit(dst, value, count);
#endif
#else
  return inline_memset_aligned_access_32bit(dst, value, count);
#endif
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LIBC_SRC_STRING_MEMORY_UTILS_RISCV_INLINE_MEMSET_H
