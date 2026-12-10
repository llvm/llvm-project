//===-- RISC-V implementation of memory function building blocks ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides x86 specific building blocks to compose memory functions.
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIBC_SRC_STRING_MEMORY_UTILS_OP_RISCV_H
#define LLVM_LIBC_SRC_STRING_MEMORY_UTILS_OP_RISCV_H

#include "src/__support/macros/attributes.h" // LIBC_INLINE
#include "src/__support/macros/config.h"     // LIBC_NAMESPACE_DECL
#include "src/__support/macros/properties/architectures.h"

#if defined(LIBC_TARGET_ARCH_IS_ANY_RISCV)

#include "src/__support/common.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/string/memory_utils/op_generic.h"

#if defined(LIBC_TARGET_CPU_HAS_RISCV_RVV)
#include <riscv_vector.h>
#endif

namespace LIBC_NAMESPACE_DECL {
namespace generic {

///////////////////////////////////////////////////////////////////////////////
// Specializations for uint16_t
template <> struct cmp_is_expensive<uint16_t> : public cpp::false_type {};
template <> LIBC_INLINE bool eq<uint16_t>(CPtr p1, CPtr p2, size_t offset) {
  return load<uint16_t>(p1, offset) == load<uint16_t>(p2, offset);
}
template <>
LIBC_INLINE uint32_t neq<uint16_t>(CPtr p1, CPtr p2, size_t offset) {
  return load<uint16_t>(p1, offset) ^ load<uint16_t>(p2, offset);
}
template <>
LIBC_INLINE MemcmpReturnType cmp<uint16_t>(CPtr p1, CPtr p2, size_t offset) {
  return static_cast<int32_t>(load_be<uint16_t>(p1, offset)) -
         static_cast<int32_t>(load_be<uint16_t>(p2, offset));
}
template <>
LIBC_INLINE MemcmpReturnType cmp_neq<uint16_t>(CPtr p1, CPtr p2, size_t offset);

///////////////////////////////////////////////////////////////////////////////
// Specializations for uint32_t
template <> struct cmp_is_expensive<uint32_t> : public cpp::false_type {};
template <> LIBC_INLINE bool eq<uint32_t>(CPtr p1, CPtr p2, size_t offset) {
  return load<uint32_t>(p1, offset) == load<uint32_t>(p2, offset);
}
template <>
LIBC_INLINE uint32_t neq<uint32_t>(CPtr p1, CPtr p2, size_t offset) {
  return load<uint32_t>(p1, offset) ^ load<uint32_t>(p2, offset);
}
template <>
LIBC_INLINE MemcmpReturnType cmp<uint32_t>(CPtr p1, CPtr p2, size_t offset) {
  const auto a = load_be<uint32_t>(p1, offset);
  const auto b = load_be<uint32_t>(p2, offset);
  return cmp_uint32_t(a, b);
}
template <>
LIBC_INLINE MemcmpReturnType cmp_neq<uint32_t>(CPtr p1, CPtr p2, size_t offset);

///////////////////////////////////////////////////////////////////////////////
// Specializations for uint64_t
template <> struct cmp_is_expensive<uint64_t> : public cpp::true_type {};
template <> LIBC_INLINE bool eq<uint64_t>(CPtr p1, CPtr p2, size_t offset) {
  return load<uint64_t>(p1, offset) == load<uint64_t>(p2, offset);
}
template <>
LIBC_INLINE uint32_t neq<uint64_t>(CPtr p1, CPtr p2, size_t offset) {
  return !eq<uint64_t>(p1, p2, offset);
}
template <>
LIBC_INLINE MemcmpReturnType cmp<uint64_t>(CPtr p1, CPtr p2, size_t offset);
template <>
LIBC_INLINE MemcmpReturnType cmp_neq<uint64_t>(CPtr p1, CPtr p2,
                                               size_t offset) {
  const auto a = load_be<uint64_t>(p1, offset);
  const auto b = load_be<uint64_t>(p2, offset);
  return cmp_neq_uint64_t(a, b);
}

} // namespace generic

namespace riscv {

#if defined(LIBC_TARGET_CPU_HAS_RISCV_RVV)
namespace rvv {
template <unsigned LMUL> LIBC_INLINE size_t vsetvl_e8(size_t avl) {
  if constexpr (LMUL == 1)
    return __riscv_vsetvl_e8m1(avl);
  else if constexpr (LMUL == 2)
    return __riscv_vsetvl_e8m2(avl);
  else if constexpr (LMUL == 4)
    return __riscv_vsetvl_e8m4(avl);
  else {
    static_assert(LMUL == 8, "Expected LMUL 1, 2, 4, or 8");
    return __riscv_vsetvl_e8m8(avl);
  }
}

template <unsigned LMUL> LIBC_INLINE size_t vsetvlmax_e8() {
  if constexpr (LMUL == 1)
    return __riscv_vsetvlmax_e8m1();
  else if constexpr (LMUL == 2)
    return __riscv_vsetvlmax_e8m2();
  else if constexpr (LMUL == 4)
    return __riscv_vsetvlmax_e8m4();
  else {
    static_assert(LMUL == 8, "Expected LMUL 1, 2, 4, or 8");
    return __riscv_vsetvlmax_e8m8();
  }
}

template <unsigned LMUL> LIBC_INLINE auto splat(uint8_t value, size_t vl) {
  if constexpr (LMUL == 1)
    return __riscv_vmv_v_x_u8m1(value, vl);
  else if constexpr (LMUL == 2)
    return __riscv_vmv_v_x_u8m2(value, vl);
  else if constexpr (LMUL == 4)
    return __riscv_vmv_v_x_u8m4(value, vl);
  else {
    static_assert(LMUL == 8, "Expected LMUL 1, 2, 4, or 8");
    return __riscv_vmv_v_x_u8m8(value, vl);
  }
}

template <typename V> LIBC_INLINE void store(Ptr dst, V value, size_t vl) {
  __riscv_vse8(reinterpret_cast<uint8_t *>(dst), value, vl);
}

// The first count lanes are active, where 1 <= count <= Width <= VLMAX.
template <size_t Width>
LIBC_INLINE void store_variable_length_masked(Ptr dst, vuint8m2_t bytes,
                                              size_t count) {
  static_assert(Width <= 64, "The byte mask must fit in one word");
  const uint64_t mask = ~uint64_t(0) >> (-count % 64);
  const auto word = __riscv_vmv_s_x_u64m1(mask, 1);
  const auto active = __riscv_vreinterpret_v_u64m1_b4(word);
  __riscv_vse8(active, reinterpret_cast<uint8_t *>(dst), bytes, Width);
}

#ifdef LIBC_TARGET_CPU_HAS_RISCV_ZVL256B
LIBC_INLINE_VAR constexpr size_t kZvlBytes = 32;
#else
LIBC_INLINE_VAR constexpr size_t kZvlBytes = 16;
#endif

LIBC_INLINE vuint8m1_t splat_zvl(uint8_t value) {
  return splat<1>(value, kZvlBytes);
}

LIBC_INLINE void store_zvl(Ptr dst, vuint8m1_t bytes) {
  store(dst, bytes, kZvlBytes);
}

} // namespace rvv
#endif // LIBC_TARGET_CPU_HAS_RISCV_RVV

} // namespace riscv

} // namespace LIBC_NAMESPACE_DECL

#endif // LIBC_TARGET_ARCH_IS_ANY_RISCV
#endif // LLVM_LIBC_SRC_STRING_MEMORY_UTILS_OP_RISCV_H
