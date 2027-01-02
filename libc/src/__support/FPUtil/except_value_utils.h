//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Helpers for exceptional, overflow, underflow, and small-argument rounding.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_FPUTIL_EXCEPT_VALUE_UTILS_H
#define LLVM_LIBC_SRC___SUPPORT_FPUTIL_EXCEPT_VALUE_UTILS_H

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/cast.h"
#include "src/__support/FPUtil/fp_bitwise.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/FPUtil/rounding_mode.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h" // LIBC_UNLIKELY
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {

namespace fputil {

// This file contains utility functions and classes to manage exceptional values
// when there are many of them.
//
// Example usage:
//
// Define list of exceptional inputs and outputs:
//   static constexpr int N = ...;  // Number of exceptional values.
//   static constexpr fputil::ExceptValues<StorageType, N> Excepts {
//     <list of input bits, output bits and offsets>
//   };
//
// Check for exceptional inputs:
//   if (auto r = Excepts.lookup(x_bits); LIBC_UNLIKELY(r.has_value()))
//     return r.value();

template <typename T, size_t N> struct ExceptValues {
  static_assert(cpp::is_floating_point_v<T>, "Must be a floating point type.");

  using StorageType = typename FPBits<T>::StorageType;

  struct Mapping {
    StorageType input;
    StorageType rnd_towardzero_result;
    StorageType rnd_upward_offset;
    StorageType rnd_downward_offset;
    StorageType rnd_tonearest_offset;
  };

  Mapping values[N];

  LIBC_INLINE LIBC_CONSTEXPR_DEFAULT cpp::optional<T>
  lookup(StorageType x_bits) const {
    for (size_t i = 0; i < N; ++i) {
      if (LIBC_UNLIKELY(x_bits == values[i].input)) {
        StorageType out_bits = values[i].rnd_towardzero_result;
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        out_bits += values[i].rnd_tonearest_offset;
#else
        switch (fputil::quick_get_round()) {
        case FE_UPWARD:
          out_bits += values[i].rnd_upward_offset;
          break;
        case FE_DOWNWARD:
          out_bits += values[i].rnd_downward_offset;
          break;
        case FE_TONEAREST:
          out_bits += values[i].rnd_tonearest_offset;
          break;
        }
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        return FPBits<T>(out_bits).get_val();
      }
    }
    return cpp::nullopt;
  }

  LIBC_INLINE LIBC_CONSTEXPR_DEFAULT cpp::optional<T>
  lookup_odd(StorageType x_abs, bool sign) const {
    for (size_t i = 0; i < N; ++i) {
      if (LIBC_UNLIKELY(x_abs == values[i].input)) {
        StorageType out_bits = values[i].rnd_towardzero_result;
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        out_bits += values[i].rnd_tonearest_offset;
#else
        switch (fputil::quick_get_round()) {
        case FE_UPWARD:
          if (sign)
            out_bits += values[i].rnd_downward_offset;
          else
            out_bits += values[i].rnd_upward_offset;
          break;
        case FE_DOWNWARD:
          // Use conditionals instead of ternary operator to work around gcc's
          // -Wconversion false positive bug:
          // https://gcc.gnu.org/bugzilla/show_bug.cgi?id=101537
          if (sign)
            out_bits += values[i].rnd_upward_offset;
          else
            out_bits += values[i].rnd_downward_offset;
          break;
        case FE_TONEAREST:
          out_bits += values[i].rnd_tonearest_offset;
          break;
        }
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        T result = FPBits<T>(out_bits).get_val();
        if (sign)
          result = -result;

        return result;
      }
    }
    return cpp::nullopt;
  }
};

namespace internal {

template <typename T> LIBC_INLINE_VAR constexpr T MIN_NORMAL_FACTOR = T(0);

#if defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT)
template <>
LIBC_INLINE_VAR constexpr float MIN_NORMAL_FACTOR<float> = 0x1.0p-126f;
#endif // LIBC_TARGET_CPU_HAS_FPU_FLOAT

#if defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
template <>
LIBC_INLINE_VAR constexpr double MIN_NORMAL_FACTOR<double> = 0x1.0p-1022;
#endif // LIBC_TARGET_CPU_HAS_FPU_DOUBLE

template <typename T>
LIBC_INLINE_VAR const volatile T MIN_NORMAL_VAL = MIN_NORMAL_FACTOR<T>;

} // namespace internal

// Helper functions to set results for exceptional cases.
// Return value_rn rounded slightly downward (value_rn - eps with
// 0 < eps < ulp(value_rn) / 2), raising FE_INEXACT if required.
// Requires |value_rn| >= 2^(E_min + FRACTION_LEN + 2) so that
// min_normal < ulp(value_rn) / 2.
template <typename T>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT T round_result_slightly_down(T value_rn) {
#if defined(LIBC_MATH_HAS_NO_EXCEPT) &&                                        \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
  return value_rn;
#else
  if (cpp::is_constant_evaluated()) {
    return value_rn;
  } else if constexpr (internal::HAS_HW_FPU<T>) {
    // Reading min_normal through const volatile prevents constant folding and
    // branch speculation while computing directed rounding and raising
    // FE_INEXACT natively in hardware.
    return value_rn - internal::MIN_NORMAL_VAL<T>;
  } else {
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    fputil::raise_except_if_required(FE_INEXACT);
    return value_rn;
#else
    volatile T tmp = value_rn;
    tmp -= FPBits<T>::min_normal().get_val();
    fputil::raise_except_if_required(FE_INEXACT);
    return tmp;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  }
#endif // LIBC_MATH_HAS_NO_EXCEPT && LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

// Return value_rn rounded slightly upward (value_rn + eps with
// 0 < eps < ulp(value_rn) / 2), raising FE_INEXACT if required.
// Requires |value_rn| >= 2^(E_min + FRACTION_LEN + 2) so that
// min_normal < ulp(value_rn) / 2.
template <typename T>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT T round_result_slightly_up(T value_rn) {
#if defined(LIBC_MATH_HAS_NO_EXCEPT) &&                                        \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
  return value_rn;
#else
  if (cpp::is_constant_evaluated()) {
    return value_rn;
  } else if constexpr (internal::HAS_HW_FPU<T>) {
    return value_rn + internal::MIN_NORMAL_VAL<T>;
  } else {
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    fputil::raise_except_if_required(FE_INEXACT);
    return value_rn;
#else
    volatile T tmp = value_rn;
    tmp += FPBits<T>::min_normal().get_val();
    fputil::raise_except_if_required(FE_INEXACT);
    return tmp;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  }
#endif // LIBC_MATH_HAS_NO_EXCEPT && LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

#if defined(LIBC_TYPES_HAS_FLOAT16) && !defined(LIBC_TARGET_CPU_HAS_FLOAT16_CVT)
template <>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT float16
round_result_slightly_down(float16 value_rn) {
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  fputil::raise_except_if_required(FE_INEXACT);
  return value_rn;
#else
  if (cpp::is_constant_evaluated()) {
    return value_rn;
  } else {
    volatile float tmp = value_rn;
    tmp -= FPBits<float16>::min_normal().get_val();
    fputil::raise_except_if_required(FE_INEXACT);
    return cast<float16>(tmp);
  }
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

template <>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT float16
round_result_slightly_up(float16 value_rn) {
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  fputil::raise_except_if_required(FE_INEXACT);
  return value_rn;
#else
  if (cpp::is_constant_evaluated()) {
    return value_rn;
  } else {
    volatile float tmp = value_rn;
    tmp += FPBits<float16>::min_normal().get_val();
    fputil::raise_except_if_required(FE_INEXACT);
    return cast<float16>(tmp);
  }
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}
#endif // LIBC_TYPES_HAS_FLOAT16 && !LIBC_TARGET_CPU_HAS_FLOAT16_CVT

// Return value_rn rounded slightly toward zero (value_rn - copysign(eps,
// value_rn) with 0 < eps < ulp(value_rn) / 2), raising FE_INEXACT if required.
// Requires |value_rn| >= 2^(E_min + FRACTION_LEN + 2).
template <typename T>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT T
round_result_slightly_toward_zero(T value_rn) {
#if defined(LIBC_MATH_HAS_NO_EXCEPT) &&                                        \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
  return value_rn;
#else
  if (cpp::is_constant_evaluated()) {
    return value_rn;
  } else if constexpr (internal::HAS_HW_FPU<T>) {
    T sign_mask = fp_and(value_rn, FPBits<T>::zero(Sign::NEG).get_val());
    T min_normal = internal::MIN_NORMAL_VAL<T>;
    T step = fp_or(min_normal, sign_mask);
    return value_rn - step;
  } else {
    return FPBits<T>(value_rn).is_neg() ? round_result_slightly_up(value_rn)
                                        : round_result_slightly_down(value_rn);
  }
#endif // LIBC_MATH_HAS_NO_EXCEPT && LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

// Return value_rn rounded slightly away from zero (value_rn + copysign(eps,
// value_rn) with 0 < eps < ulp(value_rn) / 2), raising FE_INEXACT if required.
// Requires |value_rn| >= 2^(E_min + FRACTION_LEN + 2).
template <typename T>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT T
round_result_slightly_away_from_zero(T value_rn) {
#if defined(LIBC_MATH_HAS_NO_EXCEPT) &&                                        \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
  return value_rn;
#else
  if (cpp::is_constant_evaluated()) {
    return value_rn;
  } else if constexpr (internal::HAS_HW_FPU<T>) {
    T sign_mask = fp_and(value_rn, FPBits<T>::zero(Sign::NEG).get_val());
    T min_normal = internal::MIN_NORMAL_VAL<T>;
    T step = fp_or(min_normal, sign_mask);
    return value_rn + step;
  } else {
    return FPBits<T>(value_rn).is_neg() ? round_result_slightly_down(value_rn)
                                        : round_result_slightly_up(value_rn);
  }
#endif // LIBC_MATH_HAS_NO_EXCEPT && LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

namespace internal {

template <typename T, typename EvalT, bool IsNeg>
LIBC_NOINLINE LIBC_COLD LIBC_INLINE T set_overflow_impl() {
  constexpr Sign sign = IsNeg ? Sign::NEG : Sign::POS;
  fputil::set_errno_if_required(ERANGE);
#if defined(LIBC_MATH_HAS_NO_EXCEPT) &&                                        \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
  return FPBits<T>::inf(sign).get_val();
#else
  if constexpr (!cpp::is_same_v<EvalT, void> && internal::HAS_HW_FPU<EvalT>) {
    EvalT ovf =
        internal::OVERFLOW_FACTOR<EvalT> * internal::OVERFLOW_VAL<EvalT>[IsNeg];
    if (FPBits<EvalT>(ovf).is_inf())
      return FPBits<T>::inf(sign).get_val();
    return FPBits<T>::max_normal(sign).get_val();
  } else {
    if constexpr (cpp::is_same_v<EvalT, void>)
      fputil::raise_except_if_required(FE_OVERFLOW | FE_INEXACT);
    else
      fputil::raise_overflow_except_if_required<T>();
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    int rounding = fputil::quick_get_round();
    if (rounding == FE_TOWARDZERO || (rounding == FE_DOWNWARD && !IsNeg) ||
        (rounding == FE_UPWARD && IsNeg))
      return FPBits<T>::max_normal(sign).get_val();
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    return FPBits<T>::inf(sign).get_val();
  }
#endif // LIBC_MATH_HAS_NO_EXCEPT && LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

} // namespace internal

// Set errno = ERANGE, raise FE_OVERFLOW | FE_INEXACT if required, and return
// the rounded overflow result (+/-inf or +/-max_normal) for the active
// rounding mode.
// - EvalT = T (default): uses hardware floating-point overflow when
//   HAS_HW_FPU<T> is true, otherwise raises FE_OVERFLOW | FE_INEXACT and
//   queries quick_get_round().
// - EvalT = void: integer-only constexpr path without floating-point
//   operations.
// - EvalT = float or double (when different from T): uses EvalT overflow to
//   set ERANGE, raise exceptions, and select +/-inf or +/-max_normal without
//   querying the rounding mode.
template <typename T, typename EvalT = T>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT T set_overflow(Sign sign = Sign::POS) {
  static_assert(cpp::is_floating_point_v<T>, "Must be a floating point type.");
  static_assert(cpp::is_same_v<EvalT, T> || cpp::is_same_v<EvalT, void> ||
                    cpp::is_same_v<EvalT, float> ||
                    cpp::is_same_v<EvalT, double>,
                "EvalT must be T, void, float, or double.");
  if (cpp::is_constant_evaluated())
    return FPBits<T>::inf(sign).get_val();

  if constexpr (cpp::is_same_v<EvalT, T> && internal::HAS_HW_FPU<T>) {
    fputil::set_errno_if_required(ERANGE);
#if defined(LIBC_MATH_HAS_NO_EXCEPT) &&                                        \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
    return FPBits<T>::inf(sign).get_val();
#else
    return internal::OVERFLOW_FACTOR<T> *
           internal::OVERFLOW_VAL<T>[sign.is_neg()];
#endif // LIBC_MATH_HAS_NO_EXCEPT && LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  } else {
    return sign.is_neg() ? internal::set_overflow_impl<T, EvalT, true>()
                         : internal::set_overflow_impl<T, EvalT, false>();
  }
}

// Set errno = ERANGE, raise FE_UNDERFLOW | FE_INEXACT if required, and return
// the rounded underflow result (+/-0.0 or +/-min_subnormal) for the active
// rounding mode.
template <typename T>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT T set_underflow(Sign sign = Sign::POS) {
  static_assert(cpp::is_floating_point_v<T>, "Must be a floating point type.");
  if (cpp::is_constant_evaluated())
    return FPBits<T>::zero(sign).get_val();

  fputil::set_errno_if_required(ERANGE);
#if defined(LIBC_MATH_HAS_NO_EXCEPT) &&                                        \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
  return FPBits<T>::zero(sign).get_val();
#else
  if constexpr (internal::HAS_HW_FPU<T>) {
    return internal::UNDERFLOW_FACTOR<T> *
           internal::UNDERFLOW_VAL<T>[sign.is_neg()];
  } else {
    fputil::raise_underflow_except_if_required<T>();
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    int rounding = fputil::quick_get_round();
    if ((rounding == FE_UPWARD && sign.is_pos()) ||
        (rounding == FE_DOWNWARD && sign.is_neg()))
      return FPBits<T>::min_subnormal(sign).get_val();
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    return FPBits<T>::zero(sign).get_val();
  }
#endif
}

namespace internal {

template <typename T> LIBC_INLINE_VAR constexpr bool HAS_FMA = false;
template <typename T> LIBC_INLINE_VAR constexpr T SMALL_SCALE_UP = T(0);
template <typename T> LIBC_INLINE_VAR constexpr T SMALL_SCALE_DOWN = T(0);

#ifdef LIBC_TARGET_CPU_HAS_FMA_FLOAT
template <> LIBC_INLINE_VAR constexpr bool HAS_FMA<float> = true;
#endif // LIBC_TARGET_CPU_HAS_FMA_FLOAT

#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
template <> LIBC_INLINE_VAR constexpr bool HAS_FMA<double> = true;
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE

// Scale factors 2^(FRACTION_LEN + 3) and 2^-(FRACTION_LEN + 3):
template <> LIBC_INLINE_VAR constexpr float SMALL_SCALE_UP<float> = 0x1.0p+26f;
template <>
LIBC_INLINE_VAR constexpr float SMALL_SCALE_DOWN<float> = 0x1.0p-26f;
template <> LIBC_INLINE_VAR constexpr double SMALL_SCALE_UP<double> = 0x1.0p+55;
template <>
LIBC_INLINE_VAR constexpr double SMALL_SCALE_DOWN<double> = 0x1.0p-55;

} // namespace internal

// Compute the rounded value of x + (-1)^s * x * 2^-(FRACTION_LEN + 3) for
// |x| <= 1, where s = Sign::POS (0) moves away from zero and s = Sign::NEG (1)
// moves toward zero. Raises FE_INEXACT for x != 0, and raises FE_UNDERFLOW
// (with errno = ERANGE when SetErrno is true) according to
// UnderflowAfterRounding.
template <typename T, bool SetErrno = true,
          bool UnderflowAfterRounding = UNDERFLOW_AFTER_ROUNDING>
LIBC_INLINE T round_small_add(T x, [[maybe_unused]] Sign s) {
  static_assert(cpp::is_same_v<T, float> || cpp::is_same_v<T, double>,
                "Must be float or double.");
  using Bits = FPBits<T>;
  using StorageType = typename Bits::StorageType;
  constexpr StorageType MIN_NORMAL_U = Bits::min_normal().uintval();

  // Preserve +-0.0 and flush subnormal inputs under DAZ:
  if (LIBC_UNLIKELY(x == T(0)))
    return x + x;

  Bits xbits(x);
  StorageType x_abs = xbits.abs().uintval();

#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  // Under round-to-nearest-even, |x * 2^-(FRACTION_LEN + 3)| < ulp(x) / 4, so
  // the rounded result is always x (flushed to +-0.0 under FTZ):
  bool underflow;
  if constexpr (UnderflowAfterRounding)
    underflow = x_abs < MIN_NORMAL_U;
  else
    underflow = (x_abs < MIN_NORMAL_U) || (x_abs == MIN_NORMAL_U && s.is_neg());
  if (LIBC_UNLIKELY(underflow)) {
    if constexpr (SetErrno)
      set_errno_if_required(ERANGE);
    raise_underflow_except_if_required<T>();
    if (x_abs < MIN_NORMAL_U) {
      return Bits(xbits.uintval() | MIN_NORMAL_U).get_val() -
             Bits::min_normal(xbits.sign()).get_val();
    }
  } else {
    raise_inexact_except_if_required<T>();
  }
  return x;
#else
  T res;

  if constexpr (internal::HAS_FMA<T> && (!UnderflowAfterRounding ||
                                         TARGET_CPU_UNDERFLOW_AFTER_ROUNDING)) {
    // Hardware FMA evaluates x + (-1)^s * x * 2^-(FRACTION_LEN + 3) in one
    // rounding. Skip when requesting after-rounding on before-rounding hardware
    // so FMA does not raise a spurious FE_UNDERFLOW at |x| == min_normal:
    T scale = s.is_neg() ? -internal::SMALL_SCALE_DOWN<T>
                         : internal::SMALL_SCALE_DOWN<T>;
    LIBC_DO_NOT_OPTIMIZE(scale);
    res = multiply_add(x, scale, x);
    if constexpr (!SetErrno && (UnderflowAfterRounding ==
                                TARGET_CPU_UNDERFLOW_AFTER_ROUNDING)) {
      return res;
    }
  } else if (LIBC_LIKELY(x_abs > MIN_NORMAL_U)) {
    // Normal |x| > min_normal: without FMA, x * 2^-(FRACTION_LEN + 3) becomes
    // subnormal for small normal |x| and can round to ulp(x) / 2, flush in
    // directed rounding, or raise spurious FE_UNDERFLOW. Scaling up by
    // 2^(FRACTION_LEN + 3) before adding (-1)^s * x keeps both intermediate
    // and final results normal while keeping |x| < ulp(x_scaled) / 2:
    T scale = internal::SMALL_SCALE_UP<T>;
    LIBC_DO_NOT_OPTIMIZE(scale);
    T x_scaled = multiply_add(x, scale, s.is_neg() ? -x : x);
    return x_scaled * internal::SMALL_SCALE_DOWN<T>;
  } else {
    // |x| <= min_normal (non-FMA, or after-rounding on before-rounding
    // hardware): probe the active rounding mode with +-1.0 + step_dir (raises
    // FE_INEXACT without FE_UNDERFLOW) and step the bit representation by 1 ulp
    // when rounding moves away from x:
    T one_x = Bits::one(xbits.sign()).get_val();
    T step_dir = (xbits.is_neg() != s.is_neg()) ? -internal::SMALL_SCALE_DOWN<T>
                                                : internal::SMALL_SCALE_DOWN<T>;
    LIBC_DO_NOT_OPTIMIZE(one_x);
    T probe = one_x + step_dir;
    StorageType res_u = xbits.uintval();
    if (probe != one_x)
      res_u = s.is_neg() ? (res_u - 1) : (res_u + 1);
    StorageType res_abs = res_u & Bits::EXP_SIG_MASK;
    // Produce nonzero subnormal results from normal operands so FTZ flushes
    // to +-0.0 without DAZ flushing the result when FTZ is off:
    if (res_abs != 0 && res_abs < MIN_NORMAL_U) {
      res = Bits(res_u | MIN_NORMAL_U).get_val() -
            Bits::min_normal(xbits.sign()).get_val();
    } else {
      res = Bits(res_u).get_val();
    }
  }

  // Signal underflow (and ERANGE if enabled) for |x| <= min_normal. At
  // |x| == min_normal, before-rounding underflows whenever s is negative
  // (moving toward zero), while after-rounding underflows only if res is
  // subnormal:
  if (LIBC_UNLIKELY(x_abs <= MIN_NORMAL_U)) {
    bool underflow;
    if constexpr (UnderflowAfterRounding)
      underflow = (x_abs < MIN_NORMAL_U) || !Bits(res).is_normal();
    else
      underflow = (x_abs < MIN_NORMAL_U) || s.is_neg();
    if (underflow) {
      if constexpr (SetErrno)
        set_errno_if_required(ERANGE);
      if constexpr (!internal::HAS_FMA<T> ||
                    (UnderflowAfterRounding !=
                     TARGET_CPU_UNDERFLOW_AFTER_ROUNDING))
        raise_underflow_except_if_required<T>();
    }
  }

  return res;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

// Round x + |x| * eps for |x| <= 1 (e.g. expm1 near 0):
template <bool SetErrno = true,
          bool UnderflowAfterRounding = UNDERFLOW_AFTER_ROUNDING, typename T>
LIBC_INLINE T round_small_up(T x) {
  return round_small_add<T, SetErrno, UnderflowAfterRounding>(
      x, FPBits<T>(x).sign());
}

// Round x - |x| * eps for |x| <= 1 (e.g. log1p near 0):
template <bool SetErrno = true,
          bool UnderflowAfterRounding = UNDERFLOW_AFTER_ROUNDING, typename T>
LIBC_INLINE T round_small_down(T x) {
  return round_small_add<T, SetErrno, UnderflowAfterRounding>(
      x, FPBits<T>(x).sign().negate());
}

// Round x + x * eps for |x| <= 1 (e.g. tan, asin, sinh near 0):
template <bool SetErrno = true,
          bool UnderflowAfterRounding = UNDERFLOW_AFTER_ROUNDING, typename T>
LIBC_INLINE T round_small_away_from_zero(T x) {
  return round_small_add<T, SetErrno, UnderflowAfterRounding>(x, Sign::POS);
}

// Round x - x * eps for |x| <= 1 (e.g. sin, atan, tanh near 0):
template <bool SetErrno = true,
          bool UnderflowAfterRounding = UNDERFLOW_AFTER_ROUNDING, typename T>
LIBC_INLINE T round_small_toward_zero(T x) {
  return round_small_add<T, SetErrno, UnderflowAfterRounding>(x, Sign::NEG);
}

namespace internal {

template <typename T>
using RoundFromBitsMantType =
    cpp::conditional_t<get_fp_type<T>() == FPType::X86_Binary80, uint64_t,
                       typename FPBits<T>::StorageType>;

template <typename T> struct RoundingTails;

template <> struct RoundingTails<float> {
  static constexpr float VALS[4] = {0.0f, 0.25f, 0.5f, 0.75f};
};

template <> struct RoundingTails<double> {
  static constexpr double VALS[4] = {0.0, 0.25, 0.5, 0.75};
};

} // namespace internal

// Compute the rounding increment in {0, 1} for a floating-point magnitude with
// least-significant bit lsb, half-ULP round_bit, sticky bit, and sign, raising
// FE_INEXACT iff (round_bit || sticky).
// - EvalT = void: integer-only constexpr path (uses quick_get_round() at
//   runtime, round-to-nearest-even in constant evaluation).
// - EvalT = float or double: unit-ULP hardware floating-point addition
//     base = (-1)^sign * (2^FRAC + lsb)
//     tail = (-1)^sign * (0.5 * round_bit + 0.25 * sticky)
//   without querying the rounding mode.
template <typename EvalT = void>
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT uint32_t
rounding_increment(bool lsb, bool round_bit, bool sticky,
                   [[maybe_unused]] Sign sign = Sign::POS) {
  static_assert(cpp::is_same_v<EvalT, void> || cpp::is_same_v<EvalT, float> ||
                    cpp::is_same_v<EvalT, double>,
                "EvalT must be void, float, or double.");

  uint32_t rn_inc = (round_bit && (lsb || sticky)) ? 1U : 0U;
  if (cpp::is_constant_evaluated())
    return rn_inc;

#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  if (round_bit || sticky) {
    if constexpr (cpp::is_same_v<EvalT, void>)
      fputil::raise_except_if_required(FE_INEXACT);
    else
      fputil::raise_inexact_except_if_required<EvalT>();
  }
  return rn_inc;
#else
  if constexpr (cpp::is_same_v<EvalT, void>) {
    if (!(round_bit || sticky))
      return 0U;
    fputil::raise_except_if_required(FE_INEXACT);
    switch (fputil::quick_get_round()) {
    case FE_TONEAREST:
      return rn_inc;
    case FE_UPWARD:
      return sign.is_pos() ? 1U : 0U;
    case FE_DOWNWARD:
      return sign.is_neg() ? 1U : 0U;
    default:
      return 0U;
    }
  } else {
    using EvalBits = FPBits<EvalT>;
    using U = typename EvalBits::StorageType;
    constexpr int FRAC = EvalBits::FRACTION_LEN;
    constexpr U UNIT_EXP = static_cast<U>(EvalBits::EXP_BIAS + FRAC) << FRAC;

    U sign_mask = sign.is_neg() ? EvalBits::SIGN_MASK : U(0);
    U base_bits = sign_mask | UNIT_EXP | static_cast<U>(lsb);
    unsigned tail_idx =
        (static_cast<unsigned>(round_bit) << 1) | static_cast<unsigned>(sticky);
    EvalT base = cpp::bit_cast<EvalT>(base_bits);
    EvalT tail = internal::RoundingTails<EvalT>::VALS[tail_idx];
    if (sign.is_neg())
      tail = -tail;
    LIBC_DO_NOT_OPTIMIZE_ROUNDING(tail);
    EvalT rounded = base + tail;
    return static_cast<uint32_t>(cpp::bit_cast<U>(rounded) - base_bits);
  }
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

struct RoundingIncrements {
  uint32_t inc0; // rounding increment for (round_bit = 0, sticky = 1)
  uint32_t inc1; // rounding increment for (round_bit = 1, sticky = 1)
};

// Precompute rounding increments {inc0, inc1} for strictly inexact values
// (sticky = 1) with round_bit = 0 and round_bit = 1, allowing fast passes to
// overlap rounding-mode evaluation with independent work. In all four IEEE 754
// rounding modes inc0, inc1 are in {0, 1} with inc0 <= inc1, so increment
// selection reduces to inc0 | (round_bit & inc1) or (round_bit ? inc1 : inc0).
// - EvalT = void: integer-only constexpr path (uses quick_get_round() at
//   runtime, round-to-nearest-even in constant evaluation).
// - EvalT = float or double: computes (-1)^sign * (2^FRAC + {0.25, 0.75}) in
//   EvalT arithmetic without querying the rounding mode, raising FE_INEXACT.
// - RaiseInexact: when true, guarantees FE_INEXACT is raised if required;
//   when false, skips explicit FE_INEXACT signaling (for callers that already
//   guarantee an inexact operation ran), though hardware rounding probes may
//   still raise FE_INEXACT.
template <typename EvalT = void, bool RaiseInexact = true>
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT RoundingIncrements
rounding_increments([[maybe_unused]] Sign sign = Sign::POS) {
  static_assert(cpp::is_same_v<EvalT, void> || cpp::is_same_v<EvalT, float> ||
                    cpp::is_same_v<EvalT, double>,
                "EvalT must be void, float, or double.");

  if (cpp::is_constant_evaluated())
    return {0U, 1U};

#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  if constexpr (RaiseInexact) {
    if constexpr (cpp::is_same_v<EvalT, void>)
      fputil::raise_except_if_required(FE_INEXACT);
    else
      fputil::raise_inexact_except_if_required<EvalT>();
  }
  return {0U, 1U};
#else
  if constexpr (cpp::is_same_v<EvalT, void>) {
    if constexpr (RaiseInexact)
      fputil::raise_except_if_required(FE_INEXACT);
    switch (fputil::quick_get_round()) {
    case FE_TONEAREST:
      return {0U, 1U};
    case FE_UPWARD:
      return sign.is_pos() ? RoundingIncrements{1U, 1U}
                           : RoundingIncrements{0U, 0U};
    case FE_DOWNWARD:
      return sign.is_neg() ? RoundingIncrements{1U, 1U}
                           : RoundingIncrements{0U, 0U};
    default:
      return {0U, 0U};
    }
  } else {
    using EvalBits = FPBits<EvalT>;
    using U = typename EvalBits::StorageType;
    constexpr int FRAC = EvalBits::FRACTION_LEN;
    constexpr U UNIT_EXP = static_cast<U>(EvalBits::EXP_BIAS + FRAC) << FRAC;

    U base_bits = (sign.is_neg() ? EvalBits::SIGN_MASK : U(0)) | UNIT_EXP;
    EvalT base = cpp::bit_cast<EvalT>(base_bits);
    EvalT rt0 = internal::RoundingTails<EvalT>::VALS[1];
    EvalT rt1 = internal::RoundingTails<EvalT>::VALS[3];
    if (sign.is_neg()) {
      rt0 = -rt0;
      rt1 = -rt1;
    }
    LIBC_DO_NOT_OPTIMIZE_ROUNDING(rt0, rt1);
    EvalT rr0 = base + rt0;
    EvalT rr1 = base + rt1;
    LIBC_DO_NOT_OPTIMIZE_ROUNDING(rr0, rr1);
    uint32_t inc0 = static_cast<uint32_t>(cpp::bit_cast<U>(rr0) & U(1));
    uint32_t inc1 = static_cast<uint32_t>(cpp::bit_cast<U>(rr1) & U(1));
    return {inc0, inc1};
  }
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

// Pack and round (out_exp, mant, round_bit, sticky) with sign into floating-
// point type T for all four IEEE 754 rounding modes, handling mantissa carry,
// subnormal-to-normal promotion, overflow, and FE_INEXACT. Subnormal
// FE_UNDERFLOW tininess detection is left to the caller.
// - out_exp: biased exponent in [0, MAX_BIASED_EXPONENT - 1].
// - mant:
//     * For implicit-bit IEEE 754 formats (bfloat16, float16, float, double,
//       Float128), trailing FRACTION_LEN-bit fraction in [0, 2^FRACTION_LEN-1].
//     * For X86_Binary80 (Float80 / x86 long double), 64-bit explicit
//       significand (bit 63 clear when out_exp == 0, set when out_exp >= 1).
// - EvalT = void: integer-only constexpr path.
// - EvalT = float or double: uses EvalT arithmetic for rounding and overflow
//   without querying the rounding mode.
template <typename T, typename EvalT = void>
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR_DEFAULT T
round_from_bits(uint32_t out_exp, internal::RoundFromBitsMantType<T> mant,
                bool round_bit, bool sticky, Sign sign = Sign::POS) {
  static_assert(cpp::is_floating_point_v<T>, "Must be a floating point type.");
  using Bits = FPBits<T>;
  using StorageType = typename Bits::StorageType;

  bool lsb = (static_cast<uint64_t>(mant) & 1ULL) != 0;
  uint32_t inc = rounding_increment<EvalT>(lsb, round_bit, sticky, sign);

  if constexpr (get_fp_type<T>() == FPType::X86_Binary80) {
    uint64_t new_sig = mant + inc;
    if (LIBC_UNLIKELY(out_exp == 0U)) {
      if ((new_sig >> 63) != 0)
        out_exp = 1U;
    } else if (LIBC_UNLIKELY(new_sig == 0)) {
      ++out_exp;
      new_sig = 1ULL << 63;
      if (LIBC_UNLIKELY(out_exp >= 0x7FFFU))
        return set_overflow<T, EvalT>(sign);
    }
    StorageType res_u = (static_cast<StorageType>(out_exp) << 64) |
                        static_cast<StorageType>(new_sig);
    if (sign.is_neg())
      res_u |= Bits::SIGN_MASK;
    return Bits(res_u).get_val();
  } else {
    StorageType exp_bits = static_cast<StorageType>(
        static_cast<StorageType>(out_exp) << Bits::SIG_LEN);
    StorageType res_u =
        static_cast<StorageType>(static_cast<StorageType>(exp_bits | mant) +
                                 static_cast<StorageType>(inc));
    if (LIBC_UNLIKELY(res_u >= Bits::EXP_MASK))
      return set_overflow<T, EvalT>(sign);
    if (sign.is_neg())
      res_u = static_cast<StorageType>(res_u | Bits::SIGN_MASK);
    return Bits(res_u).get_val();
  }
}

} // namespace fputil

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_FPUTIL_EXCEPT_VALUE_UTILS_H
