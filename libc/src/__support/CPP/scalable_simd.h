//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// A vector interface for algorithms that do not depend on the vector length.
///
/// The size of a scalable vector is not a compile-time constant, and such a
/// vector cannot be a class member. Thus ScalableSIMD<T> is not a vector. It
/// contains the vector types of the target for the lane type T, and static
/// functions that operate on them:
///
///   using V = cpp::ScalableSIMD<uint8_t>;
///   cpp::Vec<uint8_t> v = V::load_u(ptr);
///   cpp::Mask<uint8_t> m = V::eq(v, V::zero());
///
/// T is one of uint8_t, uint16_t, uint32_t and uint64_t. These rules are the
/// same for all implementations:
///
/// - Pointers have the alignment of T. For `load`, they have the alignment of a
///   full vector.
/// - `lanes` is a power of two.
/// - `load_n` and `store_n` access min(n, lanes) lanes. `load_n` sets the other
///   lanes to zero.
/// - `load_first_fault` reads one lane or more, and stops before a lane that
///   faults. `count` gets the number of lanes, which can also be small when no
///   lane faults. The other lanes have no specified value.
/// - `find_known_first_true`, `find_known_first_eq` and `find_known_first_ne`
///   have a result only when a lane matches. The index for a Vec2 is in its
///   2 * lanes lanes.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_H
#define LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_H

#include "hdr/stdint_proxy.h"
#include "hdr/types/size_t.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/cpu_features.h"

// Each header in scalable_simd/ defines internal::ScalableSIMDImpl.
#if defined(LIBC_TARGET_CPU_HAS_SVE)
#include "src/__support/CPP/scalable_simd/sve.h"
#elif defined(LIBC_TARGET_CPU_HAS_RISCV_V)
#include "src/__support/CPP/scalable_simd/rvv.h"
#elif LIBC_HAS_VECTOR_TYPE
#include "src/__support/CPP/scalable_simd/generic.h"
#endif // LIBC_HAS_VECTOR_TYPE

namespace LIBC_NAMESPACE_DECL {
namespace cpp {

namespace internal {
// Incomplete when no header above defines it.
template <typename T> struct ScalableSIMDImpl;
} // namespace internal

/// The vectors of the target for the lane type T.
///
///   type                       One vector.
///   pair_type                  Two consecutive vectors.
///   mask_type                  One boolean for each lane.
///   IS_SCALABLE                The vector length is known only at run time.
///   HAS_PARTIAL_LOAD_SUPPORT   load_n is one masked or length-limited load.
///   HAS_FIRST_FAULT_SUPPORT    load_first_fault is available.
///   MIN_LANES, MAX_LANES       Limits of `lanes`.
///   MIN_BYTES, MAX_BYTES       Limits of the vector size.
///
/// The two limits are equal when IS_SCALABLE is false, or when a compiler
/// option sets the length of the scalable vectors.
template <typename T> struct ScalableSIMD : internal::ScalableSIMDImpl<T> {
  using Impl = internal::ScalableSIMDImpl<T>;
  using typename Impl::mask_type;
  using typename Impl::type;

  LIBC_INLINE static type zero() { return Impl::set(0); }

  /// The lanes at index `n` and after are true.
  LIBC_INLINE static mask_type after_n(size_t n) {
    return Impl::mask_not(Impl::first_n(n));
  }

  /// Returns -1 when all lanes are false.
  LIBC_INLINE static intptr_t find_first_true(mask_type m) {
    if (Impl::all_false(m))
      return -1;
    return static_cast<intptr_t>(Impl::find_known_first_true(m));
  }
};

template <typename T> using Vec = typename ScalableSIMD<T>::type;
template <typename T> using Vec2 = typename ScalableSIMD<T>::pair_type;
template <typename T> using Mask = typename ScalableSIMD<T>::mask_type;

} // namespace cpp
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_CPP_SCALABLE_SIMD_H
