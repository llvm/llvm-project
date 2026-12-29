//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of ScalableSIMD with the RISC-V vector extension (RVV).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_RVV_H
#define LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_RVV_H

#include "hdr/limits_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/algorithm.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

#include <riscv_vector.h>

namespace LIBC_NAMESPACE_DECL {
namespace cpp {
namespace internal {

// The types, and the intrinsics that are not overloaded for T. A vector is one
// register (m1). A pair is a group of two registers (m2).
template <typename T> struct RVVIntrinsics;

// RVV puts the lane width in the names of these types and intrinsics, for
// example vuint8m1_t and __riscv_vle8_v_u8m1. Thus a macro makes the
// specialization for each width.
#define LIBC_RVV_INTRINSICS(BITS)                                              \
  template <> struct RVVIntrinsics<uint##BITS##_t> {                           \
    using T = uint##BITS##_t;                                                  \
    using type = vuint##BITS##m1_t;                                            \
    using pair_type = vuint##BITS##m2_t;                                       \
    using mask_type = vbool##BITS##_t;                                         \
    LIBC_INLINE static size_t lanes() {                                        \
      return __riscv_vsetvlmax_e##BITS##m1();                                  \
    }                                                                          \
    LIBC_INLINE static type set(T value, size_t vl) {                          \
      return __riscv_vmv_v_x_u##BITS##m1(value, vl);                           \
    }                                                                          \
    LIBC_INLINE static type set_tu(type tail, T value, size_t vl) {            \
      return __riscv_vmv_v_x_u##BITS##m1_tu(tail, value, vl);                  \
    }                                                                          \
    LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type load(const T *ptr,          \
                                                        size_t vl) {           \
      return __riscv_vle##BITS##_v_u##BITS##m1(ptr, vl);                       \
    }                                                                          \
    LIBC_INLINE static type load_tu(type tail, const T *ptr, size_t vl) {      \
      return __riscv_vle##BITS##_v_u##BITS##m1_tu(tail, ptr, vl);              \
    }                                                                          \
    LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type                             \
    load_first_fault(const T *ptr, size_t *new_vl, size_t vl) {                \
      return __riscv_vle##BITS##ff_v_u##BITS##m1(ptr, new_vl, vl);             \
    }                                                                          \
    LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static pair_type load2(const T *ptr,    \
                                                              size_t vl) {     \
      return __riscv_vle##BITS##_v_u##BITS##m2(ptr, vl);                       \
    }                                                                          \
    LIBC_INLINE static void store(T *ptr, type v, size_t vl) {                 \
      __riscv_vse##BITS##_v_u##BITS##m1(ptr, v, vl);                           \
    }                                                                          \
    LIBC_INLINE static pair_type create2(type a, type b) {                     \
      return __riscv_vcreate_v_u##BITS##m1_u##BITS##m2(a, b);                  \
    }                                                                          \
    LIBC_INLINE static type lower(pair_type v) {                               \
      return __riscv_vget_v_u##BITS##m2_u##BITS##m1(v, 0);                     \
    }                                                                          \
    LIBC_INLINE static type upper(pair_type v) {                               \
      return __riscv_vget_v_u##BITS##m2_u##BITS##m1(v, 1);                     \
    }                                                                          \
  }

LIBC_RVV_INTRINSICS(8);
LIBC_RVV_INTRINSICS(16);
LIBC_RVV_INTRINSICS(32);
// Some embedded targets do not have 64-bit lanes.
#if __riscv_v_elen >= 64
LIBC_RVV_INTRINSICS(64);
#endif

#undef LIBC_RVV_INTRINSICS

template <typename T> struct ScalableSIMDImpl {
  using Intrinsics = RVVIntrinsics<T>;
  using value_type = T;
  using type = typename Intrinsics::type;
  using pair_type = typename Intrinsics::pair_type;
  using mask_type = typename Intrinsics::mask_type;
#if defined(__riscv_v_fixed_vlen)
  static constexpr size_t MIN_BYTES = __riscv_v_fixed_vlen / CHAR_BIT;
  static constexpr size_t MAX_BYTES = MIN_BYTES;
#else
  static constexpr size_t MIN_BYTES = __riscv_v_min_vlen / CHAR_BIT;
  static constexpr size_t MAX_BYTES = 8192;
#endif
  static constexpr size_t MIN_LANES = MIN_BYTES / sizeof(T);
  static constexpr size_t MAX_LANES = MAX_BYTES / sizeof(T);
  static constexpr bool IS_SCALABLE = true;
  static constexpr bool HAS_PARTIAL_LOAD_SUPPORT = true;
  static constexpr bool HAS_FIRST_FAULT_SUPPORT = true;

  LIBC_INLINE static size_t lanes() { return Intrinsics::lanes(); }

  LIBC_INLINE static type set(T value) {
    return Intrinsics::set(value, lanes());
  }

  LIBC_INLINE static mask_type first_n(size_t n) {
    // An instruction that makes a mask does not keep the lanes after its
    // length. Thus make a vector first. An index can be too large for T.
    type zero = set(0);
    return ne(Intrinsics::set_tu(zero, 1, limit(n)), zero);
  }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type load_u(const T *ptr) {
    return Intrinsics::load(ptr, lanes());
  }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type load(const T *ptr) {
    return load_u(ptr);
  }

  LIBC_INLINE static type load_n(const T *ptr, size_t n) {
    return Intrinsics::load_tu(set(0), ptr, limit(n));
  }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type
  load_first_fault(const T *ptr, size_t &count) {
    return Intrinsics::load_first_fault(ptr, &count, lanes());
  }

  LIBC_INLINE static void store_u(type v, T *ptr) {
    Intrinsics::store(ptr, v, lanes());
  }

  LIBC_INLINE static void store_n(type v, T *ptr, size_t n) {
    Intrinsics::store(ptr, v, limit(n));
  }

  LIBC_INLINE static mask_type eq(type a, type b) {
    return __riscv_vmseq(a, b, lanes());
  }

  LIBC_INLINE static mask_type ne(type a, type b) {
    return __riscv_vmsne(a, b, lanes());
  }

  LIBC_INLINE static mask_type masked_eq(mask_type m, type a, type b) {
    return mask_and(m, eq(a, b));
  }

  LIBC_INLINE static mask_type masked_ne(mask_type m, type a, type b) {
    return mask_and(m, ne(a, b));
  }

  LIBC_INLINE static type min(type a, type b) {
    return __riscv_vminu(a, b, lanes());
  }

  LIBC_INLINE static type select(mask_type m, type a, type b) {
    return __riscv_vmerge(b, a, m, lanes());
  }

  LIBC_INLINE static mask_type mask_and(mask_type a, mask_type b) {
    return __riscv_vmand(a, b, lanes());
  }

  LIBC_INLINE static mask_type mask_or(mask_type a, mask_type b) {
    return __riscv_vmor(a, b, lanes());
  }

  LIBC_INLINE static mask_type mask_not(mask_type m) {
    return __riscv_vmnot(m, lanes());
  }

  LIBC_INLINE static bool all_false(mask_type m) {
    return __riscv_vfirst(m, lanes()) < 0;
  }

  LIBC_INLINE static size_t count_true(mask_type m) {
    return __riscv_vcpop(m, lanes());
  }

  LIBC_INLINE static size_t find_known_first_true(mask_type m) {
    return static_cast<size_t>(__riscv_vfirst(m, lanes()));
  }

  LIBC_INLINE static pair_type create2(type a, type b) {
    return Intrinsics::create2(a, b);
  }

  LIBC_INLINE static type lower(pair_type v) { return Intrinsics::lower(v); }

  LIBC_INLINE static type upper(pair_type v) { return Intrinsics::upper(v); }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static pair_type load2_u(const T *ptr) {
    return Intrinsics::load2(ptr, 2 * lanes());
  }

  LIBC_INLINE static bool any_eq(pair_type a, T value) {
    size_t vl = 2 * lanes();
    return __riscv_vfirst(__riscv_vmseq(a, value, vl), vl) >= 0;
  }

  LIBC_INLINE static bool any_ne(pair_type a, pair_type b) {
    size_t vl = 2 * lanes();
    return __riscv_vfirst(__riscv_vmsne(a, b, vl), vl) >= 0;
  }

  LIBC_INLINE static size_t find_known_first_eq(pair_type a, T value) {
    size_t vl = 2 * lanes();
    return static_cast<size_t>(__riscv_vfirst(__riscv_vmseq(a, value, vl), vl));
  }

  LIBC_INLINE static size_t find_known_first_ne(pair_type a, pair_type b) {
    size_t vl = 2 * lanes();
    return static_cast<size_t>(__riscv_vfirst(__riscv_vmsne(a, b, vl), vl));
  }

private:
  // When `n` is more than the number of lanes but less than two times this
  // number, the hardware can use a length that is less than one full vector.
  LIBC_INLINE static size_t limit(size_t n) { return cpp::min(n, lanes()); }
};

} // namespace internal
} // namespace cpp
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_RVV_H
