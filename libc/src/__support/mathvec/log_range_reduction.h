//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG_RANGE_REDUCTION_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG_RANGE_REDUCTION_H

#include "src/__support/CPP/simd.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/math/common_constants.h"

namespace LIBC_NAMESPACE_DECL {
namespace mathvec {

template <size_t N, typename Eval>
LIBC_INLINE cpp::simd<float, N> eval_reduced_log(cpp::simd<float, N> x,
                                                 Eval eval) {
  using U = cpp::simd<uint32_t, N>;
  using F = cpp::simd<float, N>;
  using D = cpp::simd<double, N>;
  using FPBits = fputil::FPBits<float>;
  using namespace common_constants_internal;
  U bits = cpp::bit_cast<U>(x);
  U ux = bits;
  cpp::simd<int32_t, N> bias = -127;
  auto exceptional = ux - 0x0080'0000U >= 0x7f00'0000U;
  F special = 0.0f;
  auto valid = (ux != 0) & (ux < 0x7f80'0000U);
  if (cpp::any_of(exceptional)) {
    U mag = ux & 0x7fff'ffffU;
    special =
        (mag == 0) ? -FPBits::inf().get_val() : FPBits::quiet_nan().get_val();
    special = ((ux == 0x7f80'0000U) | (mag >= 0x7fc0'0000U)) ? x : special;
    if (!cpp::any_of(valid))
      return special;
    // A positive subnormal is its integer significand times 2^-149.
    auto sub = ux < 0x0080'0000U;
    ux = sub ? cpp::bit_cast<U>(cpp::simd_cast<float>(ux & 0x007f'ffffU)) : ux;
    bias = sub ? -276 : -127;
  }
  auto index = (ux >> 16) & 127U;
  F u = cpp::bit_cast<F>((ux & 0x007f'ffffU) | 0x3f80'0000U);
#ifdef LIBC_TARGET_CPU_HAS_FMA_FLOAT
  F r = cpp::gather<F>(true, index, R);
  D v = cpp::simd_cast<double>(cpp::multiply_add(u, r, F(-1.0f)));
#else
  D v = cpp::simd_cast<double>(u) * cpp::gather<D>(true, index, RD) - 1.0;
#endif
  D m = cpp::simd_cast<double>(cpp::simd_cast<int32_t>(ux >> 23) + bias);
  F y = eval(v, m, index);
  return valid ? y : special;
}

} // namespace mathvec
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG_RANGE_REDUCTION_H
