//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Implementation of ScalableSIMD with cpp::simd, which has the longest fixed
/// vectors of the target.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_GENERIC_H
#define LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_GENERIC_H

#include "hdr/types/size_t.h"
#include "src/__support/CPP/algorithm.h"
#include "src/__support/CPP/simd.h"
#include "src/__support/CPP/type_traits/always_false.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/cpu_features.h"

namespace LIBC_NAMESPACE_DECL {
namespace cpp {
namespace internal {

template <typename T> struct ScalableSIMDImpl {
  using value_type = T;
  using type = simd<T>;
  struct pair_type {
    type first;
    type second;
  };
  using mask_type = simd_mask<T>;
  static constexpr size_t MAX_LANES = simd_size_v<type>;
  static constexpr size_t MIN_LANES = MAX_LANES;
  static constexpr size_t MAX_BYTES = MAX_LANES * sizeof(T);
  static constexpr size_t MIN_BYTES = MAX_BYTES;
  static constexpr bool IS_SCALABLE = false;
#if defined(LIBC_TARGET_CPU_HAS_AVX512BW)
  static constexpr bool HAS_PARTIAL_LOAD_SUPPORT = true;
#elif defined(LIBC_TARGET_CPU_HAS_MVE)
  // MVE does not have a masked load for 64-bit lanes.
  // TODO: cpp::simd has only one lane for MVE. Remove the MAX_LANES condition
  // after https://github.com/llvm/llvm-project/pull/253103.
  static constexpr bool HAS_PARTIAL_LOAD_SUPPORT = MAX_LANES > 1 &&
                                                   sizeof(T) <= 4;
#elif defined(LIBC_TARGET_CPU_HAS_AVX2)
  static constexpr bool HAS_PARTIAL_LOAD_SUPPORT = sizeof(T) >= 4;
#else
  static constexpr bool HAS_PARTIAL_LOAD_SUPPORT = false;
#endif
  static constexpr bool HAS_FIRST_FAULT_SUPPORT = false;

  LIBC_INLINE static constexpr size_t lanes() { return MAX_LANES; }

  LIBC_INLINE static type set(T value) { return splat<T>(value); }

  LIBC_INLINE static mask_type first_n(size_t n) {
    constexpr type INDICES = iota<T>();
    return simd_cast<bool>(INDICES < set(static_cast<T>(cpp::min(n, lanes()))));
  }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type load_u(const T *ptr) {
    return cpp::load<simd<T>>(ptr);
  }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static type load(const T *ptr) {
    return cpp::load<simd<T>>(ptr, /*aligned=*/true);
  }

  LIBC_INLINE static type load_n(const T *ptr, size_t n) {
    if constexpr (MAX_LANES == 1)
      return simd<T>(n == 0 ? T(0) : *ptr);
    else
      return load_masked<simd<T>>(first_n(n), ptr, simd<T>{});
  }

  // A function that is not a template must have this declaration, although it
  // calls the function only when HAS_FIRST_FAULT_SUPPORT is true.
  LIBC_INLINE static type load_first_fault(const T *, size_t &) {
    static_assert(cpp::always_false<T>,
                  "The target does not have first-fault loads");
    return {};
  }

  LIBC_INLINE static void store_u(type v, T *ptr) { cpp::store(v, ptr); }

  LIBC_INLINE static void store_n(type v, T *ptr, size_t n) {
    if constexpr (MAX_LANES == 1) {
      if (n != 0)
        *ptr = v[0];
    } else {
      store_masked<simd<T>>(first_n(n), v, ptr);
    }
  }

  LIBC_INLINE static mask_type eq(type a, type b) {
    return simd_cast<bool>(a == b);
  }

  LIBC_INLINE static mask_type ne(type a, type b) {
    return simd_cast<bool>(a != b);
  }

  LIBC_INLINE static mask_type masked_eq(mask_type m, type a, type b) {
    return m & eq(a, b);
  }

  LIBC_INLINE static mask_type masked_ne(mask_type m, type a, type b) {
    return m & ne(a, b);
  }

  LIBC_INLINE static type min(type a, type b) { return cpp::min(a, b); }

  LIBC_INLINE static type select(mask_type m, type a, type b) {
    return cpp::select(m, a, b);
  }

  LIBC_INLINE static mask_type mask_and(mask_type a, mask_type b) {
    return a & b;
  }

  LIBC_INLINE static mask_type mask_or(mask_type a, mask_type b) {
    return a | b;
  }

  LIBC_INLINE static mask_type mask_not(mask_type m) { return ~m; }

  LIBC_INLINE static bool all_false(mask_type m) { return none_of(m); }

  LIBC_INLINE static size_t count_true(mask_type m) {
    return static_cast<size_t>(popcount(m));
  }

  LIBC_INLINE static size_t find_known_first_true(mask_type m) {
    return static_cast<size_t>(find_first_set(m));
  }

  LIBC_INLINE static pair_type create2(type a, type b) { return {a, b}; }

  LIBC_INLINE static type lower(pair_type v) { return v.first; }

  LIBC_INLINE static type upper(pair_type v) { return v.second; }

  LIBC_INLINE_NO_SANITIZE_OOB_ACCESS static pair_type load2_u(const T *ptr) {
    return create2(load_u(ptr), load_u(ptr + lanes()));
  }

  LIBC_INLINE static bool any_eq(pair_type a, T value) {
    return any_of(eq(a.first, set(value)) | eq(a.second, set(value)));
  }

  LIBC_INLINE static bool any_ne(pair_type a, pair_type b) {
    return any_of(ne(a.first, b.first) | ne(a.second, b.second));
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
};

} // namespace internal
} // namespace cpp
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_GENERIC_H
