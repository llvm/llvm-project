//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD sinh.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHF_H

#include "src/__support/CPP/simd.h"
#define LIBC_MATH_HAS_NO_ERRNO
#define LIBC_MATH_HAS_NO_EXCEPT
#define LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#include "sinhfcoshf_utils.h"
#include "src/__support/math/sinhf.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

template <size_t N>
LIBC_INLINE cpp::simd<float, N> sinhf(cpp::simd<float, N> x) {
  using UInt = cpp::simd<uint32_t, N>;
  const UInt abs_bits = cpp::bit_cast<UInt>(x) & 0x7fff'ffffU;
  const auto fast = (abs_bits >= 0x3da0'0001U) & (abs_bits <= 0x42b3'ffffU);
  if (!cpp::all_of(fast))
    return cpp::map(x, [](float a) { return math::sinhf(a); });

  return internal::eval_sinhfcoshf<true>(x);
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHF_H
