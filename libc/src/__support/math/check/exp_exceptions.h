//===-- Check exceptions for exp functions ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_CHECK_EXP_EXCEPTIONS_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_CHECK_EXP_EXCEPTIONS_H

#include "hdr/fenv_macros.h"
#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"

namespace LIBC_NAMESPACE_DECL {

namespace math {

namespace check {

namespace exp_internal {

// Builds a wide bit pattern from its high and low 64-bit halves.
template <typename StorageType>
LIBC_INLINE constexpr StorageType make_bits(uint64_t hi, uint64_t lo) {
  return (StorageType(hi) << 64) | StorageType(lo);
}

// Thresholds for exp(x), keyed by the floating-point format, so that all types
// sharing a format (e.g. long double, float128 and fputil::Float128) use the
// same constants:
// - UPPER_BITS: bit pattern of the smallest value that will cause overflow,
//     UPPER = round(log(max_normal), precision, RU).
// - LOWER_BITS: bit pattern of the largest value that will cause underflow,
//     LOWER = round(log(min_normal), precision, RD).
// For each format, round-to-nearest overflow (exp(x) >= max_normal + ulp/2)
// and tininess detected after rounding start at the same UPPER and LOWER.
template <fputil::FPType> struct FormatBounds;

template <> struct FormatBounds<fputil::FPType::IEEE754_Binary16> {
  // Computed as (Sollya syntax):
  // > f16_max = 2^15 * (2 - 2^-10);
  // > upper = round(log(f16_max), 11, RU);
  // upper = 0x1.63p3
  static constexpr uint16_t UPPER_BITS = 0x498c;
  // > f16_min = 2^-14;
  // > lower = round(log(f16_min), 11, RD);
  // lower = -0x1.36cp3
  static constexpr uint16_t LOWER_BITS = 0xc8db;
};

template <> struct FormatBounds<fputil::FPType::BFloat16> {
  // Computed as (Sollya syntax):
  // > bf16_max = 2^127 * (2 - 2^-7);
  // > upper = round(log(bf16_max), 8, RU);
  // upper = 0x1.64p6
  static constexpr uint16_t UPPER_BITS = 0x42b2;
  // > bf16_min = 2^-126;
  // > lower = round(log(bf16_min), 8, RD);
  // lower = -0x1.5ep6
  static constexpr uint16_t LOWER_BITS = 0xc2af;
};

template <> struct FormatBounds<fputil::FPType::IEEE754_Binary32> {
  // Smallest value that will cause overflow, generated from Sollya:
  // > float_max = 2^127 * (2 - 2^-23);
  // > upper = round(log(float_max), SG, RU);
  // > printfloat(upper);
  // upper = 0x1.62e43p6
  static constexpr uint32_t UPPER_BITS = 0x42b1'7218;
  // Largest value that will cause underflow, generated from Sollya:
  // > float_min = 2^-126;
  // > lower = round(log(float_min), SG, RD);
  // > printfloat(lower);
  // lower = -0x1.5d58ap6
  static constexpr uint32_t LOWER_BITS = 0xc2ae'ac50;
};

template <> struct FormatBounds<fputil::FPType::IEEE754_Binary64> {
  // Smallest value that will cause overflow, generated from Sollya:
  // > double_max = 2^1023 * (2 - 2^-52);
  // > upper = round(log(double_max), D, RU);
  // > printdouble(upper);
  // upper = 0x1.62e42fefa39fp9
  static constexpr uint64_t UPPER_BITS = 0x4086'2e42'fefa'39f0;
  // Largest value that will cause underflow, generated from Sollya:
  // > double_min = 2^-1022;
  // > lower = round(log(double_min), D, RD);
  // > printdouble(lower);
  // lower = -0x1.6232bdd7abcd3p9
  static constexpr uint64_t LOWER_BITS = 0xc086'232b'dd7a'bcd3;
};

template <> struct FormatBounds<fputil::FPType::X86_Binary80> {
  using StorageType = fputil::FPRep<fputil::FPType::X86_Binary80>::StorageType;
  // Computed as (Sollya syntax):
  // > f80_max = 2^16383 * (2 - 2^-63);
  // > upper = round(log(f80_max), 64, RU);
  // upper = 0x1.62e42fefa39ef358p13
  static constexpr StorageType UPPER_BITS =
      make_bits<StorageType>(0x400c, 0xb172'17f7'd1cf'79ac);
  // > f80_min = 2^-16382;
  // > lower = round(log(f80_min), 64, RD);
  // lower = -0x1.62d918ce2421d66p13
  static constexpr StorageType LOWER_BITS =
      make_bits<StorageType>(0xc00c, 0xb16c'8c67'1210'eb30);
};

template <> struct FormatBounds<fputil::FPType::IEEE754_Binary128> {
  using StorageType =
      fputil::FPRep<fputil::FPType::IEEE754_Binary128>::StorageType;
  // Computed as (Sollya syntax):
  // > f128_max = 2^16383 * (2 - 2^-112);
  // > upper = round(log(f128_max), 113, RU);
  // upper = 0x1.62e42fefa39ef35793c7673007e6p13
  static constexpr StorageType UPPER_BITS =
      make_bits<StorageType>(0x400c'62e4'2fef'a39e, 0xf357'93c7'6730'07e6);
  // > f128_min = 2^-16382;
  // > lower = round(log(f128_min), 113, RD);
  // lower = -0x1.62d918ce2421d65ff90ac8f4ce66p13
  static constexpr StorageType LOWER_BITS =
      make_bits<StorageType>(0xc00c'62d9'18ce'2421, 0xd65f'f90a'c8f4'ce66);
};

template <typename T> using Bounds = FormatBounds<fputil::get_fp_type<T>()>;

} // namespace exp_internal

template <typename T> LIBC_INLINE int exp_exceptions(T x, int rounding_mode) {
  using FPBits = typename fputil::FPBits<T>;
  using StorageType = typename FPBits::StorageType;
  using Bounds = exp_internal::Bounds<T>;

  FPBits x_bits(x);
  if (x_bits.is_signaling_nan())
    return FE_INVALID;
  if (x_bits.is_inf_or_nan() || x_bits.is_zero())
    return 0;
  StorageType x_u = x_bits.uintval();
  if (x_u >= Bounds::UPPER_BITS && x_bits.is_pos())
    return (rounding_mode == FE_TONEAREST || rounding_mode == FE_UPWARD)
               ? (FE_OVERFLOW | FE_INEXACT)
               : FE_INEXACT;
  if (x_u >= Bounds::LOWER_BITS)
    return FE_UNDERFLOW | FE_INEXACT;
  return FE_INEXACT;
}

} // namespace check

} // namespace math

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_CHECK_EXP_EXCEPTIONS_H
