//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Fast rounding to the nearest integer for floating-point numbers.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_FPUTIL_NEAREST_INTEGER_H
#define LLVM_LIBC_SRC___SUPPORT_FPUTIL_NEAREST_INTEGER_H

#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/rounding_builtins.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h" // LIBC_UNLIKELY

namespace LIBC_NAMESPACE_DECL {
namespace fputil {
namespace generic {

// Fast rounding to a nearest integer. When hardware roundeven is available,
// fputil::nearest_integer dispatches to it instead (rounding ties to even).
LIBC_INLINE constexpr float nearest_integer(float x) {
  if (x < 0x1p24f && x > -0x1p24f) {
    float r = x < 0 ? (x - 0x1.0p23f) + 0x1.0p23f : (x + 0x1.0p23f) - 0x1.0p23f;
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    float diff = x - r;
    // The expression above is correct for FE_TONEAREST. For other rounding
    // modes, it may be off by 1, which is corrected below.
    if (LIBC_UNLIKELY(diff > 0.5f))
      return r + 1.0f;
    if (LIBC_UNLIKELY(diff < -0.5f))
      return r - 1.0f;
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    return r;
  }
  return x;
}

LIBC_INLINE constexpr double nearest_integer(double x) {
  if (x < 0x1p53 && x > -0x1p53) {
    double r = x < 0 ? (x - 0x1.0p52) + 0x1.0p52 : (x + 0x1.0p52) - 0x1.0p52;
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    double diff = x - r;
    // The expression above is correct for FE_TONEAREST. For other rounding
    // modes, it may be off by 1, which is corrected below.
    if (LIBC_UNLIKELY(diff > 0.5))
      return r + 1.0;
    if (LIBC_UNLIKELY(diff < -0.5))
      return r - 1.0;
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    return r;
  }
  return x;
}

} // namespace generic

namespace internal {

template <typename T>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT T nearest_integer_impl(T x) {
  if constexpr (HAS_ROUNDEVEN<T>) {
    if (!cpp::is_constant_evaluated())
      return hardware_roundeven(x);
  }
  return generic::nearest_integer(x);
}

} // namespace internal

LIBC_INLINE LIBC_CONSTEXPR_DEFAULT float nearest_integer(float x) {
  return internal::nearest_integer_impl(x);
}

LIBC_INLINE LIBC_CONSTEXPR_DEFAULT double nearest_integer(double x) {
  return internal::nearest_integer_impl(x);
}

} // namespace fputil
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_FPUTIL_NEAREST_INTEGER_H
