//===-- SIMD sinhf/coshf kernel --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHFCOSHF_UTILS_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHFCOSHF_UTILS_H

#include "src/__support/CPP/simd.h"
#include "src/__support/math/exp10f_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace mathvec {
namespace internal {

LIBC_INLINE double hyperbolic_scale(int k) {
  const uint64_t hi = static_cast<uint64_t>(k >> ExpBase::MID_BITS) << 52;
  return cpp::bit_cast<double>(
      static_cast<uint64_t>(ExpBase::EXP_2_MID[k & ExpBase::MID_MASK]) + hi);
}

// Keep the scalar range-reduction choices and table. Vectorize polynomial
// evaluation and reconstruction after collecting the per-lane scale factors.
template <bool IsSinh, size_t N>
LIBC_INLINE cpp::simd<float, N> eval_sinhfcoshf(cpp::simd<float, N> input) {
  using Double = cpp::simd<double, N>;
  const Double x = cpp::simd_cast<double>(input);
  Double kd, mh_p, mh_m;
  for (size_t i = 0; i < N; ++i) {
    const double lane = x[i];
#ifdef LIBC_TARGET_CPU_HAS_NEAREST_INT
    const int k =
        static_cast<int>(fputil::nearest_integer(ExpBase::LOG2_B * lane));
#else
    const int k = static_cast<int>(
        fputil::multiply_add(lane, ExpBase::LOG2_B, lane < 0.0 ? -0.5 : 0.5));
#endif
    kd[i] = static_cast<double>(k);
    mh_p[i] = hyperbolic_scale(k);
    mh_m[i] = hyperbolic_scale(-k);
  }
  const Double sum = mh_p + mh_m;
  const Double diff = mh_p - mh_m;
  const Double dx =
      cpp::multiply_add(kd, Double(ExpBase::M_LOGB_2_LO),
                        cpp::multiply_add(kd, Double(ExpBase::M_LOGB_2_HI), x));
  const Double dx2 = dx * dx;
  const Double even =
      cpp::multiply_add(dx2,
                        cpp::multiply_add(dx2, Double(ExpBase::COEFFS[2] * 0.5),
                                          Double(ExpBase::COEFFS[0] * 0.5)),
                        Double(0.5));
  const Double odd =
      cpp::multiply_add(dx2,
                        cpp::multiply_add(dx2, Double(ExpBase::COEFFS[3] * 0.5),
                                          Double(ExpBase::COEFFS[1] * 0.5)),
                        Double(0.5));
  if constexpr (IsSinh)
    return cpp::simd_cast<float>(cpp::multiply_add(dx * sum, odd, even * diff));
  else
    return cpp::simd_cast<float>(cpp::multiply_add(dx * diff, odd, even * sum));
}

} // namespace internal
} // namespace mathvec
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHFCOSHF_UTILS_H
