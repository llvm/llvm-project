//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD exp2m1.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_EXP2M1F_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_EXP2M1F_H

#include "src/__support/CPP/simd.h"

#if !defined(LIBC_MATH_HAS_NO_ERRNO) || !defined(LIBC_MATH_HAS_NO_EXCEPT) ||   \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#error "mathvec option macros must be defined on the command line"
#endif

#include "src/__support/math/exp2m1f.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> exp2m1f(cpp::simd<float, N> x) {
  // All finite x >= 128 take the scalar overflow path.
  const auto bits = cpp::bit_cast<cpp::simd<uint32_t, N>>(x);
  if (cpp::all_of((bits - 0x4300'0000U) < (0x7f80'0000U - 0x4300'0000U)))
    return fputil::set_overflow<float>();

#ifdef LIBC_TARGET_CPU_HAS_SSE2
  using D = cpp::simd<double, N>;
  using I = cpp::simd<int32_t, N>;
  using L = cpp::simd<int64_t, N>;
  using U = cpp::simd<uint64_t, N>;
  const auto magnitude = bits & 0x7fff'ffffU;
  if (cpp::all_of(magnitude < 0x0080'0000U)) {
    // In units of 2^-149 the scalar tiny polynomial reduces to m*ln(2).
    // The result is still subnormal or zero. Round before restoring its sign.
    const D m = cpp::simd_cast<double>(cpp::simd_cast<int32_t>(magnitude));
    const D product = m * 0x1.62e42fefa39f3p-1;
    const auto rounded = cpp::bit_cast<U>(product + 0x1.8p52);
    return cpp::bit_cast<cpp::simd<float, N>>(
        cpp::simd_cast<uint32_t>(rounded) | (bits & 0x8000'0000U));
  }
  if (cpp::all_of(bits == bits[0]))
    return math::exp2m1f(x[0]);
  if (cpp::all_of(magnitude <= 0x3d00'0000U)) {
    // Match the scalar small polynomial and its exceptional inputs.
    const D a = cpp::simd_cast<double>(x);
    const D t = a * a;
    const D c0 =
        cpp::multiply_add(a, D(0x1.ebfbdff82c57bp-3), D(0x1.62e42fefa39f3p-1));
    const D c1 =
        cpp::multiply_add(a, D(0x1.3b2ab6fc92f5dp-7), D(0x1.c6b08d6f2d7aap-5));
    const D c2 = cpp::multiply_add(a, D(0x1.43090e61e6af1p-13),
                                   D(0x1.5d897cfe27125p-10));
    auto y = cpp::simd_cast<float>(
        a * cpp::multiply_add(t, cpp::multiply_add(t, c2, c1), c0));
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
    const auto hard = (bits == 0x2d9b'6e47U) | (bits == 0x3611'249bU) |
                      (bits == 0x35e8'b690U) | (bits == 0x388b'ca4fU) |
                      (bits == 0xacce'1f0fU) | (bits == 0xafa6'c4daU) |
                      (bits == 0xbad3'7562U) | (bits == 0xbcf3'a937U);
    if (cpp::any_of(hard))
      for (size_t i = 0; i < N; ++i)
        if (hard[i])
          y[i] = math::exp2m1f(x[i]);
#endif
    return y;
  }
  auto repair = (magnitude <= 0x3d00'0000U) | (magnitude > 0x7f80'0000U);
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  repair |=
      (bits == 0x3f0b'54b9U) | (bits == 0xbd4f'8956U) | (bits == 0xbd6f'3dceU);
#endif
  // Clamp saturation lanes and remove NaNs before converting to an index.
  const auto clean = repair ? 0.0f : x;
  const auto a = clean >= 128.0f ? 128.0f : (clean <= -25.0f ? -25.0f : clean);
#ifdef LIBC_TARGET_CPU_HAS_NEAREST_INT
  const auto kf = cpp::roundeven(a * 32.0f);
  const I k = cpp::simd_cast<int32_t, float, N>(kf);
#else
  const I k = cpp::simd_cast<int32_t>(a * 32.0f + (a < 0.0f ? -0.5f : 0.5f));
  const auto kf = cpp::simd_cast<float>(k);
#endif
  const D lo = cpp::simd_cast<double, float, N>(a - kf * 0x1p-5f);
  const L mid = cpp::gather<L>(true, k & ExpBase::MID_MASK, ExpBase::EXP_2_MID);
  const auto hi = cpp::simd_cast<int64_t, int32_t, N>(k >> ExpBase::MID_BITS);
  const D mh =
      cpp::bit_cast<D>(cpp::bit_cast<U>(mid) + (cpp::bit_cast<U>(hi) << 52));

  // Same range reduction and polynomial as scalar exp2m1f.
  const D t = lo * lo;
  const D c1 = cpp::multiply_add(lo, D(0x1.62e42fefa39efp-1), D(1.0));
  const D c2 =
      cpp::multiply_add(lo, D(0x1.c6b08d7061695p-5), D(0x1.ebfbdff8131c4p-3));
  const D c3 =
      cpp::multiply_add(lo, D(0x1.5d88091198529p-10), D(0x1.3b2b1bee74b2ap-7));
  const D p = cpp::multiply_add(t, cpp::multiply_add(t, c3, c2), c1);
  auto y = cpp::simd_cast<float, double, N>(cpp::multiply_add(mh, p, D(-1.0)));
  if (cpp::any_of(repair)) {
    for (size_t i = 0; i < N; ++i)
      if (repair[i])
        y[i] = math::exp2m1f(x[i]);
  }
  return y;
#else
  return cpp::map(x, [](float a) { return math::exp2m1f(a); });
#endif
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_EXP2M1F_H
