//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of ScalableSIMD with the Arm Scalable Vector Extension (SVE).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_SVE_H
#define LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_SVE_H

#include "hdr/limits_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"

#include <arm_sve.h>

namespace LIBC_NAMESPACE_DECL {
namespace cpp {
namespace internal {

// A predicate has one bit for each byte of a vector. In the predicates of this
// class, only the lowest bit of a lane can be set.
template <typename T> struct ScalableSIMDImpl {
  using value_type = T;
  // arm_sve.h has no template that gives the vector types for T. The overloaded
  // loads return them, thus a specialization for each T is not necessary.
  using type = decltype(svld1(svptrue_b8(), static_cast<const T *>(nullptr)));
  using pair_type =
      decltype(svld2(svptrue_b8(), static_cast<const T *>(nullptr)));
  using mask_type = svbool_t;
#if defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS > 0
  static constexpr size_t MIN_BYTES = __ARM_FEATURE_SVE_BITS / CHAR_BIT;
  static constexpr size_t MAX_BYTES = MIN_BYTES;
#else
  static constexpr size_t MIN_BYTES = 16;
  static constexpr size_t MAX_BYTES = 256;
#endif
  static constexpr size_t MIN_LANES = MIN_BYTES / sizeof(T);
  static constexpr size_t MAX_LANES = MAX_BYTES / sizeof(T);
  static constexpr bool IS_SCALABLE = true;
  static constexpr bool HAS_PARTIAL_LOAD_SUPPORT = true;
  static constexpr bool HAS_FIRST_FAULT_SUPPORT = true;

  LIBC_INLINE static size_t lanes() { return svcntb() / sizeof(T); }

  LIBC_INLINE static type set(T value) {
    if constexpr (sizeof(T) == 1)
      return svdup_u8(value);
    else if constexpr (sizeof(T) == 2)
      return svdup_u16(value);
    else if constexpr (sizeof(T) == 4)
      return svdup_u32(value);
    else
      return svdup_u64(value);
  }

  LIBC_INLINE static mask_type first_n(size_t n) {
    uint64_t start = 0;
    uint64_t limit = n;
    if constexpr (sizeof(T) == 1)
      return svwhilelt_b8(start, limit);
    else if constexpr (sizeof(T) == 2)
      return svwhilelt_b16(start, limit);
    else if constexpr (sizeof(T) == 4)
      return svwhilelt_b32(start, limit);
    else
      return svwhilelt_b64(start, limit);
  }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type load_u(const T *ptr) {
    return svld1(all_lanes(), ptr);
  }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type load(const T *ptr) {
    return load_u(ptr);
  }

  LIBC_INLINE static type load_n(const T *ptr, size_t n) {
    return svld1(first_n(n), ptr);
  }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type
  load_first_fault(const T *ptr, size_t &count) {
    // A function call does not preserve the first-fault register. Thus, do not
    // call a function between svsetffr and svrdffr_z.
    mask_type all = all_lanes();
    svsetffr();
    type v = svldff1(all, ptr);
    mask_type loaded = svrdffr_z(all);
    count = count_true(loaded);
    return v;
  }

  LIBC_INLINE static void store_u(type v, T *ptr) {
    svst1(all_lanes(), ptr, v);
  }

  LIBC_INLINE static void store_n(type v, T *ptr, size_t n) {
    svst1(first_n(n), ptr, v);
  }

  LIBC_INLINE static mask_type eq(type a, type b) {
    return masked_eq(all_lanes(), a, b);
  }

  LIBC_INLINE static mask_type ne(type a, type b) {
    return masked_ne(all_lanes(), a, b);
  }

  LIBC_INLINE static mask_type masked_eq(mask_type m, type a, type b) {
    return svcmpeq(m, a, b);
  }

  LIBC_INLINE static mask_type masked_ne(mask_type m, type a, type b) {
    return svcmpne(m, a, b);
  }

  LIBC_INLINE static type min(type a, type b) {
    return svmin_x(all_lanes(), a, b);
  }

  LIBC_INLINE static type select(mask_type m, type a, type b) {
    return svsel(m, a, b);
  }

  LIBC_INLINE static mask_type mask_and(mask_type a, mask_type b) {
    return svand_z(all_lanes(), a, b);
  }

  LIBC_INLINE static mask_type mask_or(mask_type a, mask_type b) {
    return svorr_z(all_lanes(), a, b);
  }

  LIBC_INLINE static mask_type mask_not(mask_type m) {
    return svnot_z(all_lanes(), m);
  }

  LIBC_INLINE static bool all_false(mask_type m) {
    return !svptest_any(all_lanes(), m);
  }

  LIBC_INLINE static size_t count_true(mask_type m) {
    if constexpr (sizeof(T) == 1)
      return svcntp_b8(all_lanes(), m);
    else if constexpr (sizeof(T) == 2)
      return svcntp_b16(all_lanes(), m);
    else if constexpr (sizeof(T) == 4)
      return svcntp_b32(all_lanes(), m);
    else
      return svcntp_b64(all_lanes(), m);
  }

  LIBC_INLINE static size_t find_known_first_true(mask_type m) {
    return count_true(svbrkb_z(all_lanes(), m));
  }

  LIBC_INLINE static pair_type create2(type a, type b) {
    return svcreate2(a, b);
  }

  LIBC_INLINE static type lower(pair_type v) { return svget2(v, 0); }

  LIBC_INLINE static type upper(pair_type v) { return svget2(v, 1); }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static pair_type load2_u(const T *ptr) {
    return create2(load_u(ptr), load_u(ptr + lanes()));
  }

  LIBC_INLINE static bool any_eq(pair_type a, T value) {
    // The minimum has a zero lane when one of the two vectors has one.
    if (__builtin_constant_p(value) && value == 0)
      return !all_false(eq(min(lower(a), upper(a)), set(0)));
    return !all_false(
        mask_or(eq(lower(a), set(value)), eq(upper(a), set(value))));
  }

  LIBC_INLINE static bool any_ne(pair_type a, pair_type b) {
    return !all_false(mask_or(ne(lower(a), lower(b)), ne(upper(a), upper(b))));
  }

  LIBC_INLINE static size_t find_known_first_eq(pair_type a, T value) {
    mask_type m = eq(lower(a), set(value));
    if (!all_false(m))
      return find_known_first_true(m);
    return lanes() + find_known_first_true(eq(upper(a), set(value)));
  }

  LIBC_INLINE static size_t find_known_first_ne(pair_type a, pair_type b) {
    mask_type m = ne(lower(a), lower(b));
    if (!all_false(m))
      return find_known_first_true(m);
    return lanes() + find_known_first_true(ne(upper(a), upper(b)));
  }

private:
  LIBC_INLINE static mask_type all_lanes() {
    if constexpr (sizeof(T) == 1)
      return svptrue_b8();
    else if constexpr (sizeof(T) == 2)
      return svptrue_b16();
    else if constexpr (sizeof(T) == 4)
      return svptrue_b32();
    else
      return svptrue_b64();
  }
};

} // namespace internal
} // namespace cpp
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_SVE_H
