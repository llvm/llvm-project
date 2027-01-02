//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD log10.
///
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG10F_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG10F_H

#include "src/__support/CPP/simd.h"

#if !defined(LIBC_MATH_HAS_NO_ERRNO) || !defined(LIBC_MATH_HAS_NO_EXCEPT) ||   \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#error "mathvec option macros must be defined on the command line"
#endif

#include "src/__support/math/log10f.h"
#include "src/__support/mathvec/log_range_reduction.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> log10f(cpp::simd<float, N> x) {
  using U = cpp::simd<uint32_t, N>;
  using D = cpp::simd<double, N>;
  using namespace math::double_eval::log10f_internal;
  U bits = cpp::bit_cast<U>(x);
  if (N == 1 || cpp::all_of(bits == bits[0]))
    return math::log10f(x[0]);
  auto y = eval_reduced_log(x, [](const D &v, const D &m, auto index) {
    D base = cpp::gather<D>(true, index, LOG10_R);
    D p0 = cpp::multiply_add(v, D(COEFFS[0]), base);
    D p1 = cpp::multiply_add(v, D(COEFFS[2]), D(COEFFS[1]));
    D p2 = cpp::multiply_add(v, D(COEFFS[4]), D(COEFFS[3]));
    D vv = v * v;
    D lo = cpp::multiply_add(vv, cpp::multiply_add(vv, p2, p1), p0);
    return cpp::simd_cast<float>(cpp::multiply_add(m, D(LOG10_2), lo));
  });
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  // Use the scalar accurate pass only in lanes with a hard-to-round input.
  auto hard =
      (bits == 0x0efe'ee7aU) | (bits == 0x3f5f'de1bU) | (bits == 0x3f80'70d8U);
#ifndef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  hard |= (bits == 0x08ae'a356U) | (bits == 0x120b'93dcU) |
          (bits == 0x13ae'78d3U) | (bits == 0x4f13'4f83U) |
          (bits == 0x7956'ba5eU);
#endif
  if (LIBC_UNLIKELY(cpp::any_of(hard)))
    for (size_t i = 0; i < N; ++i)
      if (hard[i])
        y[i] = math::log10f(x[i]);
#endif
  return y;
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG10F_H
