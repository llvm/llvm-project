//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD tanh.
///
//===----------------------------------------------------------------------===//
#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_TANHF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_TANHF_H

#include "sinhfcoshf_utils.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> tanhf(cpp::simd<float, N> x) {
  using F = cpp::simd<float, N>;
  using U = cpp::simd<uint32_t, N>;
  U bits = cpp::bit_cast<U>(x);
  U abs = bits & 0x7fff'ffffU;
  auto tiny = abs <= 0x3280'0000U;
  if (cpp::all_of(tiny))
    return x;
  auto saturated = (abs >= 0x4170'0000U) & (abs <= 0x7f80'0000U);
  U one = (bits & 0x8000'0000U) | 0x3f80'0000U;
  if (cpp::all_of(saturated))
    return cpp::bit_cast<F>(one);

  if constexpr (N > cpp::internal::native_vector_size<double>) {
    auto halves = cpp::split<N / 2, N - N / 2>(x);
    return cpp::concat(tanhf(cpp::get<0>(halves)), tanhf(cpp::get<1>(halves)));
  } else {
    using D = cpp::simd<double, N>;
    auto small = ~tiny & (abs <= 0x3da0'0000U);
    auto regular = (abs > 0x3da0'0000U) & (abs < 0x4170'0000U);
    F result = x;
    if (cpp::any_of(small)) {
      D xd = cpp::simd_cast<double>(small ? x : F(0.0f));
      D x2 = xd * xd, x4 = x2 * x2;
      D c0 = x2 * -0x1.5555555555555p-2;
      D c1 = cpp::multiply_add(x2, D(-0x1.ba1ba1ba1ba1cp-5),
                               D(0x1.1111111111111p-3));
      D c2 = cpp::multiply_add(x2, D(-0x1.226e355e6c23dp-7),
                               D(0x1.664f4882c10fap-6));
      D p = cpp::multiply_add(x4, cpp::multiply_add(x4, c2, c1), c0);
      result =
          small ? cpp::simd_cast<float>(cpp::multiply_add(xd, p, xd)) : result;
    }
    if (cpp::any_of(regular)) {
      D xd = cpp::simd_cast<double>(regular ? x : F(0.0f));
      constexpr double LOG2_E_EXP2_6 = ExpBase::LOG2_B * 2.0;
      cpp::simd<int32_t, N> mk;
#ifdef LIBC_TARGET_CPU_HAS_NEAREST_INT
      mk = -cpp::simd_cast<int32_t>(cpp::roundeven(xd * LOG2_E_EXP2_6));
#else
      D half = (xd < 0.0) ? D(0.5) : D(-0.5);
      mk = cpp::simd_cast<int32_t>(
          cpp::multiply_add(-xd, D(LOG2_E_EXP2_6), half));
#endif
      D k = cpp::simd_cast<double>(-mk);
      D scale = sinhfcoshf_internal::scale(mk);
      D dx = cpp::multiply_add(
          k, D(ExpBase::M_LOGB_2_LO * 0.5),
          cpp::multiply_add(k, D(ExpBase::M_LOGB_2_HI * 0.5), xd));
      D dx2 = dx * dx;
      D c0 = cpp::multiply_add(dx, D(2.0), D(1.0));
      D c1 =
          cpp::multiply_add(dx, D(0x1.555555555cd67p0), D(0x1.ffffffffe5bc8p0));
      D c2 = cpp::multiply_add(dx, D(0x1.11112a0e34bdbp-2),
                               D(0x1.5555c2a9b48b4p-1));
      D r = cpp::multiply_add(dx2, cpp::multiply_add(dx2, c2, c1), c0);
      result =
          regular ? cpp::simd_cast<float>((r - scale) / (r + scale)) : result;
    }
    auto large = abs >= 0x4170'0000U;
    if (LIBC_UNLIKELY(cpp::any_of(large))) {
      auto nan = abs > 0x7f80'0000U;
      F nan_value = (nan ? x : F(0.0f)) + F(1.0f);
      result = large ? (nan ? nan_value : cpp::bit_cast<F>(one)) : result;
    }
    return result;
  }
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_TANHF_H
