//===-- Strlen implementation for aarch64 ---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIBC_SRC_STRING_MEMORY_UTILS_AARCH64_INLINE_STRLEN_H
#define LLVM_LIBC_SRC_STRING_MEMORY_UTILS_AARCH64_INLINE_STRLEN_H

#include "src/__support/macros/properties/cpu_features.h"

#if defined(__ARM_NEON)
#include "src/__support/CPP/bit.h" // countr_zero
#include <arm_neon.h>
#include <stddef.h> // size_t
namespace LIBC_NAMESPACE_DECL {
namespace internal::neon {
[[maybe_unused]] LIBC_NO_SANITIZE_OOB_ACCESS LIBC_INLINE static size_t
string_length(const char *src) {
  using Vector __attribute__((may_alias)) = uint8x8_t;

  uintptr_t misalign_bytes = reinterpret_cast<uintptr_t>(src) % sizeof(Vector);
  const Vector *block_ptr =
      reinterpret_cast<const Vector *>(src - misalign_bytes);
  Vector v = *block_ptr;
  Vector vcmp = vceqz_u8(v);
  uint64x1_t cmp_mask = vreinterpret_u64_u8(vcmp);
  uint64_t cmp = vget_lane_u64(cmp_mask, 0);
  cmp = cmp >> (misalign_bytes << 3);
  if (cmp)
    return cpp::countr_zero(cmp) >> 3;

  while (true) {
    ++block_ptr;
    v = *block_ptr;
    vcmp = vceqz_u8(v);
    cmp_mask = vreinterpret_u64_u8(vcmp);
    cmp = vget_lane_u64(cmp_mask, 0);
    if (cmp)
      return static_cast<size_t>(reinterpret_cast<uintptr_t>(block_ptr) -
                                 reinterpret_cast<uintptr_t>(src) +
                                 (cpp::countr_zero(cmp) >> 3));
  }
}
} // namespace internal::neon
} // namespace LIBC_NAMESPACE_DECL
#endif // __ARM_NEON

#ifdef LIBC_TARGET_CPU_HAS_SVE
#include "src/__support/macros/optimization.h"
#include <arm_sve.h>
namespace LIBC_NAMESPACE_DECL {
namespace internal::sve {
// The index of the first true lane of `lanes`.
LIBC_INLINE size_t first_lane(svbool_t lanes) {
  svbool_t all = svptrue_b8();
  return svcntp_b8(all, svbrkb_b_z(all, lanes));
}

// The first step reads FIRST_VECTORS vectors at `src` when they are in one
// page. The loop reads two vectors at a multiple of two vector sizes. Such
// loads cannot touch a page that the string does not touch, because a page is
// not smaller than 4096 bytes and a vector is not larger than 256 bytes.
[[maybe_unused]] LIBC_NO_SANITIZE_OOB_ACCESS LIBC_INLINE static size_t
string_length(const char *src) {
  constexpr size_t MIN_PAGE_SIZE = 4096;
  constexpr size_t FIRST_VECTORS = 4;
  const uint8_t *begin = reinterpret_cast<const uint8_t *>(src);
  uintptr_t address = reinterpret_cast<uintptr_t>(src);
  svbool_t all = svptrue_b8();
  size_t vector_size = svcntb();
  // The bytes before `checked` are not null.
  const uint8_t *checked;
  if (LIBC_LIKELY(address % MIN_PAGE_SIZE + FIRST_VECTORS * vector_size <=
                  MIN_PAGE_SIZE)) {
    for (size_t i = 0; i < FIRST_VECTORS; ++i) {
      svbool_t nul = svcmpeq_n_u8(all, svld1_vnum_u8(all, begin, i), 0);
      if (svptest_any(all, nul))
        return i * vector_size + first_lane(nul);
    }
    checked = begin + FIRST_VECTORS * vector_size;
  } else {
    // The aligned vector that contains `src`, without the lanes before `src`,
    // then the next aligned vector.
    size_t before = address % vector_size;
    const uint8_t *block = begin - before;
    svbool_t valid = svnot_b_z(all, svwhilelt_b8_u64(0, before));
    svbool_t nul0 = svcmpeq_n_u8(valid, svld1_u8(all, block), 0);
    if (svptest_any(all, nul0))
      return first_lane(nul0) - before;
    svbool_t nul1 = svcmpeq_n_u8(all, svld1_vnum_u8(all, block, 1), 0);
    if (svptest_any(all, nul1))
      return vector_size + first_lane(nul1) - before;
    checked = block + 2 * vector_size;
  }
  const uint8_t *block =
      checked - reinterpret_cast<uintptr_t>(checked) % (2 * vector_size);
  // The first vector of the two that the last step read, and the lanes where
  // one of the two has a null byte.
  svuint8_t first;
  svbool_t nul;
  // This form maintains less counter than a do-while loop.
  for (;; block += 2 * vector_size) {
    first = svld1_u8(all, block);
    svuint8_t second = svld1_vnum_u8(all, block, 1);
    // A byte of the minimum is null when one of the vectors has a null byte.
    nul = svcmpeq_n_u8(all, svmin_u8_x(all, first, second), 0);
    if (svptest_any(all, nul))
      break;
  }
  // When the first vector has no null byte, `nul` has the lanes of the null
  // bytes of the second vector. The vector that has the first null byte
  // changes with the length and the alignment of the string, thus a branch on
  // it is hard to predict. The result is selected without a branch.
  svbool_t first_nul = svcmpeq_n_u8(all, first, 0);
  size_t lane_in_first = first_lane(first_nul);
  size_t lane_in_second = vector_size + first_lane(nul);
  return static_cast<size_t>(block - begin) +
         (svptest_any(all, first_nul) ? lane_in_first : lane_in_second);
}
} // namespace internal::sve
} // namespace LIBC_NAMESPACE_DECL
#endif // LIBC_TARGET_CPU_HAS_SVE

namespace LIBC_NAMESPACE_DECL {
namespace internal::arch_vector {
[[maybe_unused]] LIBC_INLINE size_t string_length(const char *src) {
#ifdef LIBC_TARGET_CPU_HAS_SVE
  return sve::string_length(src);
#elif defined(__ARM_NEON)
  return neon::string_length(src);
#endif
}
} // namespace internal::arch_vector
} // namespace LIBC_NAMESPACE_DECL
#endif // LLVM_LIBC_SRC_STRING_MEMORY_UTILS_AARCH64_INLINE_STRLEN_H
