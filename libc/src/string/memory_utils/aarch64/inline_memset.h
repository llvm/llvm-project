//===-- Memset implementation for aarch64 -----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LIBC_SRC_STRING_MEMORY_UTILS_AARCH64_INLINE_MEMSET_H
#define LIBC_SRC_STRING_MEMORY_UTILS_AARCH64_INLINE_MEMSET_H

#include "src/__support/macros/attributes.h"   // LIBC_INLINE, LIBC_FLATTEN
#include "src/__support/macros/config.h"       // LIBC_NAMESPACE_DECL
#include "src/__support/macros/optimization.h" // LIBC_LOOP_NOUNROLL
#include "src/__support/macros/properties/compiler.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/string/memory_utils/generic/aligned_access.h"
#include "src/string/memory_utils/op_aarch64.h"
#include "src/string/memory_utils/op_generic.h"
#include "src/string/memory_utils/utils.h" // Ptr, CPtr

#include <stddef.h> // size_t

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace LIBC_NAMESPACE_DECL {
namespace aarch64 {

struct MemsetNoFpTraits {
  using Block = uint64_t;

  LIBC_INLINE static Block splat(uint8_t value) {
    return generic::splat<uint64_t>(value);
  }

  LIBC_INLINE static void store16(Ptr dst, Block value) {
    generic::store<uint64_t>(dst, value);
    generic::store<uint64_t>(dst + 8, value);
  }
};

#if defined(__ARM_NEON)
struct MemsetNeonTraits {
  using Block = uint8x16_t;

  LIBC_INLINE static Block splat(uint8_t value) { return vdupq_n_u8(value); }

  LIBC_INLINE static void store16(Ptr dst, Block value) {
    vst1q_u8(reinterpret_cast<uint8_t *>(dst), value);
  }
};
#endif // defined(__ARM_NEON)

template <typename Traits>
LIBC_INLINE void store32(Ptr dst, typename Traits::Block value) {
  Traits::store16(dst, value);
  Traits::store16(dst + 16, value);
}

template <typename Traits>
LIBC_INLINE void store64(Ptr dst, typename Traits::Block value) {
  store32<Traits>(dst, value);
  store32<Traits>(dst + 32, value);
}

template <size_t ALIGN> LIBC_INLINE Ptr align_to_next(Ptr ptr) {
  return assume_aligned<ALIGN>(ptr + distance_to_next_aligned<ALIGN>(ptr));
}

template <typename Traits>
LIBC_INLINE static void inline_memset_aarch64_impl(Ptr dst, uint8_t value,
                                                   size_t count) {
  if (count < 8) {
    if (count >= 4) {
      generic::Memset<uint32_t>::head_tail(dst, value, count);
      return;
    }
    if (count != 0) {
      generic::Memset<uint8_t>::block(dst, value);
      if (count > 1)
        generic::Memset<uint16_t>::tail(dst, value, count);
    }
    return;
  }

  if (count <= 96) {
    if (count <= 16) {
      generic::Memset<uint64_t>::head_tail(dst, value, count);
      return;
    }

    Ptr dst_end = dst + count;
    const auto VEC = Traits::splat(value);
    if (count <= 32) {
      Traits::store16(dst, VEC);
      Traits::store16(dst_end - 16, VEC);
      return;
    }
    store32<Traits>(dst, VEC);
    if (count > 64)
      store32<Traits>(dst + 32, VEC);
    store32<Traits>(dst_end - 32, VEC);
    return;
  }

  Ptr dst_end = dst + count;
#if !defined(LIBC_COMPILER_IS_MSVC) &&                                         \
    defined(LIBC_TARGET_CPU_HAS_ARM_UNALIGNED) &&                              \
    (defined(__ARM_NEON) || defined(LIBC_COMPILER_IS_CLANG))
  // Use DC ZVA for large zero-fills when the hardware supports 64-byte ZVA
  // blocks. For no-FP builds this is restricted to Clang, because GCC always
  // defines __ARM_FEATURE_UNALIGNED even under -mstrict-align (where DC ZVA
  // faults with the MMU disabled). Zero [dst, align_to_next<64>(dst) + 64)
  // with ordinary stores so the first DC ZVA target has zero overlap with
  // preceding stores (avoiding store-to-DC-ZVA stalls on misaligned buffers),
  // and keep [zva_end, dst_end) (length in [64, 127]) as ordinary stores so
  // the tail never collides with the last DC ZVA line.
  if (count >= 448 && value == 0 && has_zva64()) {
    const auto ZERO = Traits::splat(0);
    store64<Traits>(dst, ZERO);
    Ptr aligned64 = align_to_next<64>(dst);
    store64<Traits>(aligned64, ZERO);
    Ptr p = aligned64 + 64;
    // p is in [dst + 65, dst + 128] and count >= 448, so dst_end - p >= 320
    // and zva_end >= p + 256.
    Ptr zva_end = assume_aligned<64>((dst_end - 64) -
                                     distance_to_align_down<64>(dst_end));
    dc_zva_range(p, zva_end);
    store64<Traits>(zva_end, ZERO);
    store64<Traits>(dst_end - 64, ZERO);
    return;
  }
#endif // !defined(LIBC_COMPILER_IS_MSVC) &&
       // defined(LIBC_TARGET_CPU_HAS_ARM_UNALIGNED) &&
       // (defined(__ARM_NEON) || defined(LIBC_COMPILER_IS_CLANG))

  const auto VEC = Traits::splat(value);
  Traits::store16(dst, VEC);
  Ptr p = align_to_next<16>(dst);
  // p is in [dst + 1, dst + 16] and count >= 97, so dst_end - p >= 81 and
  // iters >= 1.
  size_t iters = static_cast<size_t>(dst_end - p - 1) / 64;
  LIBC_LOOP_NOUNROLL
  do {
    store64<Traits>(p, VEC);
    p += 64;
  } while (--iters != 0);
  store64<Traits>(dst_end - 64, VEC);
}

} // namespace aarch64

[[maybe_unused]] LIBC_INLINE LIBC_FLATTEN static void
inline_memset_aarch64_no_fp(Ptr dst, uint8_t value, size_t count) {
  aarch64::inline_memset_aarch64_impl<aarch64::MemsetNoFpTraits>(dst, value,
                                                                 count);
}

#if defined(__ARM_NEON)
[[maybe_unused]] LIBC_INLINE LIBC_FLATTEN static void
inline_memset_aarch64_with_fp(Ptr dst, uint8_t value, size_t count) {
  aarch64::inline_memset_aarch64_impl<aarch64::MemsetNeonTraits>(dst, value,
                                                                 count);
}
#endif

LIBC_UNUSED LIBC_INLINE LIBC_FLATTEN static void
inline_memset_aarch64_dispatch(Ptr dst, uint8_t value, size_t count) {
#if !defined(LIBC_TARGET_CPU_HAS_ARM_UNALIGNED)
  // When unaligned accesses are disallowed (Clang -mstrict-align, e.g. with the
  // MMU disabled; GCC always defines __ARM_FEATURE_UNALIGNED), both overlapping
  // unaligned stores and DC ZVA (which faults on Device memory) must be
  // avoided.
  return inline_memset_aligned_access_64bit(dst, value, count);
#elif defined(__ARM_NEON)
  return inline_memset_aarch64_with_fp(dst, value, count);
#else
  return inline_memset_aarch64_no_fp(dst, value, count);
#endif
}

} // namespace LIBC_NAMESPACE_DECL

#endif // LIBC_SRC_STRING_MEMORY_UTILS_AARCH64_INLINE_MEMSET_H
