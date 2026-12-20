//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Common header for multiply-add and multiply-sub implementations.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_FPUTIL_MULTIPLY_ADD_H
#define LLVM_LIBC_SRC___SUPPORT_FPUTIL_MULTIPLY_ADD_H

#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/fma_builtins.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"

namespace LIBC_NAMESPACE_DECL {
namespace fputil {

// Compute x * y + z, using hardware FMA when available.
template <typename T>
LIBC_INLINE constexpr cpp::enable_if_t<(sizeof(T) > sizeof(double)), T>
multiply_add(const T &x, const T &y, const T &z) {
  T prod = x * y;
  return prod + z;
}

template <typename T>
LIBC_ALWAYS_INLINE constexpr cpp::enable_if_t<(sizeof(T) <= sizeof(double)), T>
multiply_add(T x, T y, T z) {
  if constexpr (HAS_FMA<T>) {
    if (!cpp::is_constant_evaluated())
      return internal::hardware_fma(x, y, z);
  }
  T prod = x * y;
  return prod + z;
}

// Compute x * y - z, using hardware FMA when available.
template <typename T>
LIBC_INLINE constexpr cpp::enable_if_t<(sizeof(T) > sizeof(double)), T>
multiply_sub(const T &x, const T &y, const T &z) {
  T prod = x * y;
  return prod - z;
}

template <typename T>
LIBC_ALWAYS_INLINE constexpr cpp::enable_if_t<(sizeof(T) <= sizeof(double)), T>
multiply_sub(T x, T y, T z) {
  if constexpr (HAS_FMA<T>) {
    if (!cpp::is_constant_evaluated())
      return internal::hardware_fms(x, y, z);
  }
  T prod = x * y;
  return prod - z;
}

// Compute x - y * z, using hardware FMA when available.
// Without FMA, when directed rounding modes (FE_UPWARD / FE_DOWNWARD) may be
// active, evaluate x + ((-y) * z) instead of x - (y * z) for floating-point
// types so that (-y) * z is rounded in the same direction as the outer sum
// when y or z is constant (e.g., for x = min_denormal and 0 < z < 1 in
// FE_UPWARD, RU(x + RU((-x) * z)) = x, whereas RU(x - RU(x * z)) = 0).
template <typename T>
LIBC_INLINE constexpr cpp::enable_if_t<(sizeof(T) > sizeof(double)), T>
sub_multiply(const T &x, const T &y, const T &z) {
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  if constexpr (cpp::is_floating_point_v<T>) {
    T prod = (-y) * z;
    return x + prod;
  }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  T prod = y * z;
  return x - prod;
}

template <typename T>
LIBC_ALWAYS_INLINE constexpr cpp::enable_if_t<(sizeof(T) <= sizeof(double)), T>
sub_multiply(T x, T y, T z) {
  if constexpr (HAS_FMA<T>) {
    if (!cpp::is_constant_evaluated())
      return internal::hardware_fnma(y, z, x);
  }
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  if constexpr (cpp::is_floating_point_v<T>) {
    T prod = (-y) * z;
    return x + prod;
  }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  T prod = y * z;
  return x - prod;
}

} // namespace fputil
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_FPUTIL_MULTIPLY_ADD_H
