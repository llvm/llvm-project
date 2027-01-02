//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD rsqrt.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_RSQRTF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_RSQRTF_H

#include "src/__support/CPP/simd.h"

#if !defined(LIBC_MATH_HAS_NO_ERRNO) || !defined(LIBC_MATH_HAS_NO_EXCEPT) ||   \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#error "mathvec option macros must be defined on the command line"
#endif

#include "src/__support/math/rsqrtf.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> rsqrtf(cpp::simd<float, N> x) {
#if __has_builtin(__builtin_elementwise_sqrt)
  using U = cpp::simd<uint32_t, N>;
  const U bits = cpp::bit_cast<U>(x);
  if (cpp::all_of(bits == 0x7f80'0000U))
    return 0.0f;
  if (cpp::all_of((bits > 0U) & (bits < 0x7f80'0000U))) {
    const auto d = cpp::simd_cast<double, float, N>(x);
    return cpp::simd_cast<float, double, N>(1.0 /
                                            __builtin_elementwise_sqrt(d));
  }
#endif

  return cpp::map(x, [](float a) { return math::rsqrtf(a); });
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_RSQRTF_H
