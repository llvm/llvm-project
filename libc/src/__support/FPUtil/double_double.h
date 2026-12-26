//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Utilities for double-double and float-float arithmetic.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_FPUTIL_DOUBLE_DOUBLE_H
#define LLVM_LIBC_SRC___SUPPORT_FPUTIL_DOUBLE_DOUBLE_H

#include "src/__support/CPP/bit.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/fp_bitwise.h"
#include "src/__support/FPUtil/multiply_add.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h" // LIBC_DO_NOT_OPTIMIZE_ROUNDING
#include "src/__support/macros/properties/cpu_features.h" // TargetCpuHasFma
#include "src/__support/number_pair.h"

namespace LIBC_NAMESPACE_DECL {
namespace fputil {

template <typename T> struct DefaultSplit;
template <> struct DefaultSplit<float> {
  static constexpr size_t VALUE = 12;
};
template <> struct DefaultSplit<double> {
  static constexpr size_t VALUE = 27;
};

using DoubleDouble = NumberPair<double>;
using FloatFloat = NumberPair<float>;

// Dekker's FastTwoSum:
//   r_hi + r_lo ~ a + b
// In precision `p`, it's exact if `lsb(a) >= ulp(b)` and one of the following
// conditions satisfies:
//   (i)   rounding mode = RN
//   (ii)  e_a - e_b <= p
//   (iii) rounding mode = RD and b >= 0
//   (iv)  rounding mode = RU and b <= 0
//   (v)   rounding mode = RZ and ab >= 0
// Otherwise, the errors err = (a + b) - (r_hi + r_lo) is bounded by:
//   |err| <= 2^(-2p + 1) * ufp(a + b) <= 2^(-2p + 1) * ufp(r_hi)
// when `lsb(a) >= ulp(b)`.
// In particular,
//   |err| <=  2^-47 * ufp(r_hi) for single precision,
//         <= 2^-105 * ufp(r_hi) for double precision.
// If the condition `lsb(a) >= ulp(b)` does NOT satisfy, then:
//   |err| < 3 * 2^(-p) * |r_hi|.
// Reference:
//   Jeannerod, C.-P. and Zimmermann, P., "FastTwoSum revisited", ARITH 2025,
//     <https://www.arith2025.org/proceedings/215900a141.pdf>.
template <bool FAST2SUM = true, typename T = double>
LIBC_INLINE constexpr NumberPair<T> exact_add(T a, T b) {
  NumberPair<T> r;
  if constexpr (FAST2SUM) {
    r.hi = a + b;
    T t = r.hi - a;
    r.lo = b - t;
  } else {
    r.hi = a + b;
    T t1 = r.hi - a;
    T t2 = r.hi - t1;
    T t3 = b - t1;
    T t4 = a - t2;
    r.lo = t3 + t4;
  }
  return r;
}

template <bool FAST2SUM = true, typename T = double>
LIBC_INLINE constexpr NumberPair<T> exact_sub(T a, T b) {
  NumberPair<T> r;
  if constexpr (FAST2SUM) {
    r.hi = a - b;
    T t = a - r.hi;
    r.lo = t - b;
  } else {
    r.hi = a - b;
    T t1 = r.hi - a;
    T t2 = r.hi - t1;
    T t3 = a - t2;
    T t4 = b + t1;
    r.lo = t3 - t4;
  }
  return r;
}

// Following the above analysis of FastTwoSum,
// If `lsb(a.hi) >= ulp(b.hi)`, then the errors:
//   err = (a.hi + a.lo + b.hi + b.lo) - (r.hi - r.lo) is bounded by:
//   |err| < 2^(-2p) * ufp(r.hi) + 2^(-p + 2) * ufp(a.lo + b.lo).
template <bool FAST2SUM = true, typename T>
LIBC_INLINE constexpr NumberPair<T> add(const NumberPair<T> &a,
                                        const NumberPair<T> &b) {
  NumberPair<T> r = exact_add<FAST2SUM>(a.hi, b.hi);
  T lo = a.lo + b.lo;
  T r_lo = r.lo + lo;
  return exact_add<FAST2SUM>(r.hi, r_lo);
}

// Assumption: when FAST2SUM = true, |a.hi| >= |b|
template <bool FAST2SUM = true, typename T>
LIBC_INLINE constexpr NumberPair<T> add(const NumberPair<T> &a, T b) {
  NumberPair<T> r = exact_add<FAST2SUM>(a.hi, b);
  T r_lo = r.lo + a.lo;
  return exact_add<FAST2SUM>(r.hi, r_lo);
}

// Assumption: when FAST2SUM = true, |a| >= |b.hi|.
template <bool FAST2SUM = true, typename T>
LIBC_INLINE constexpr NumberPair<T> add(T a, const NumberPair<T> &b) {
  NumberPair<T> r = exact_add<FAST2SUM>(a, b.hi);
  T r_lo = r.lo + b.lo;
  return exact_add<FAST2SUM>(r.hi, r_lo);
}

// Assumption: when FAST2SUM = true, |a.hi| >= |b.hi|.
template <bool FAST2SUM = true, typename T>
LIBC_INLINE constexpr NumberPair<T> sub(const NumberPair<T> &a,
                                        const NumberPair<T> &b) {
  NumberPair<T> r = exact_sub<FAST2SUM>(a.hi, b.hi);
  T lo = a.lo - b.lo;
  T r_lo = r.lo + lo;
  return exact_add<FAST2SUM>(r.hi, r_lo);
}

// Assumption: when FAST2SUM = true, |a.hi| >= |b|.
template <bool FAST2SUM = true, typename T>
LIBC_INLINE constexpr NumberPair<T> sub(const NumberPair<T> &a, T b) {
  NumberPair<T> r = exact_sub<FAST2SUM>(a.hi, b);
  T r_lo = r.lo + a.lo;
  return exact_add<FAST2SUM>(r.hi, r_lo);
}

// Assumption: when FAST2SUM = true, |a| >= |b.hi|.
template <bool FAST2SUM = true, typename T>
LIBC_INLINE constexpr NumberPair<T> sub(T a, const NumberPair<T> &b) {
  NumberPair<T> r = exact_sub<FAST2SUM>(a, b.hi);
  T r_lo = r.lo - b.lo;
  return exact_add<FAST2SUM>(r.hi, r_lo);
}

// Veltkamp's Splitting for double precision.
// Note: This is proved to be correct for all rounding modes:
//   Zimmermann, P., "Note on the Veltkamp/Dekker Algorithms with Directed
//   Roundings," https://inria.hal.science/hal-04480440.
// Default splitting constant = 2^ceil(prec(double)/2) + 1 = 2^27 + 1.
template <typename T = double, size_t N = DefaultSplit<T>::VALUE>
LIBC_INLINE constexpr NumberPair<T> split(T a) {
  NumberPair<T> r;
  // CN = 2^N.
  constexpr T CN = static_cast<T>(1 << N);
  constexpr T C = CN + T(1);
  T t1 = C * a;
  T t2 = a - t1;
  r.hi = t1 + t2;
  r.lo = a - r.hi;
  return r;
}

// Helper for non-fma exact mult where the first number is already split.
template <typename T = double, size_t SPLIT_B = DefaultSplit<T>::VALUE>
LIBC_INLINE constexpr NumberPair<T> exact_mult(const NumberPair<T> &as, T a,
                                               T b) {
  NumberPair<T> bs = split<T, SPLIT_B>(b);
  NumberPair<T> r;

  r.hi = a * b;
  T t1 = as.hi * bs.hi - r.hi;
  T t2 = as.hi * bs.lo + t1;
  T t3 = as.lo * bs.hi + t2;
  r.lo = as.lo * bs.lo + t3;

  return r;
}

// Note: When FMA instruction is not available, the `exact_mult` function is
// only correct for round-to-nearest mode.  See:
//   Zimmermann, P., "Note on the Veltkamp/Dekker Algorithms with Directed
//   Roundings," https://inria.hal.science/hal-04480440.
// Using Theorem 1 in the paper above, without FMA instruction, if we restrict
// the generated constants to precision <= 51, and splitting it by 2^28 + 1,
// then a * b = r.hi + r.lo is exact for all rounding modes.
template <typename T = double, size_t SPLIT_B = DefaultSplit<T>::VALUE>
LIBC_INLINE constexpr NumberPair<T> exact_mult(T a, T b) {
  NumberPair<T> r;

  if constexpr (TargetCpuHasFma<T>::VALUE) {
    r.hi = a * b;
    // Prevent `-r.hi` inside `multiply_sub` from being rewritten into
    // `a * (-b)` when `a * b` is duplicated (e.g. by SLP vectorization), which
    // breaks directed rounding modes (`RU(a * (-b)) != -RU(a * b)`).
    LIBC_DO_NOT_OPTIMIZE_ROUNDING(r.hi);
    r.lo = fputil::multiply_sub(a, b, r.hi);
  } else {
    // Dekker's Product.
    NumberPair<T> as = split(a);

    r = exact_mult<T, SPLIT_B>(as, a, b);
  }

  return r;
}

template <typename T = double>
LIBC_INLINE constexpr NumberPair<T> quick_mult(T a, const NumberPair<T> &b) {
  NumberPair<T> r = exact_mult(a, b.hi);
  r.lo = multiply_add(a, b.lo, r.lo);
  return r;
}

template <size_t SPLIT_B = 27>
LIBC_INLINE constexpr DoubleDouble quick_mult(const DoubleDouble &a,
                                              const DoubleDouble &b) {
  DoubleDouble r = exact_mult<double, SPLIT_B>(a.hi, b.hi);
  double t1 = multiply_add(a.hi, b.lo, r.lo);
  double t2 = multiply_add(a.lo, b.hi, t1);
  r.lo = t2;
  return r;
}

// Assuming |c| >= |a * b|.
template <>
LIBC_INLINE constexpr DoubleDouble
multiply_add<DoubleDouble>(const DoubleDouble &a, const DoubleDouble &b,
                           const DoubleDouble &c) {
  return add(c, quick_mult(a, b));
}

// Assuming |a * b| >= |c|.
template <>
LIBC_INLINE DoubleDouble multiply_sub<DoubleDouble>(const DoubleDouble &a,
                                                    const DoubleDouble &b,
                                                    const DoubleDouble &c) {
  return sub(quick_mult(a, b), c);
}

// Assuming |a| >= |b * c|.
template <>
LIBC_INLINE DoubleDouble sub_multiply<DoubleDouble>(const DoubleDouble &a,
                                                    const DoubleDouble &b,
                                                    const DoubleDouble &c) {
  return sub(a, quick_mult(b, c));
}

// Compute a * b ~ r.hi + r.lo using bitmask splitting when FMA is not
// available. Assuming no overflow or underflow, without FMA:
// - When ACCURATE is true (default):
//   - float: a * b = r.hi + r.lo is exact for all rounding modes.
//   - double: |(a * b) - (r.hi + r.lo)| <= 2^-104 * |a * b| for all rounding
//     modes, and a * b = r.hi + r.lo is exact for all rounding modes if either
//     input has precision <= 52 (or prec(a) + prec(b) <= 105).
// - When ACCURATE is false:
//   - float:  |(a * b) - (r.hi + r.lo)| <= 2^-33 * |a * b| for all rounding
//     modes.
//   - double: |(a * b) - (r.hi + r.lo)| <= 2^-75 * |a * b| for all rounding
//     modes.
template <bool ACCURATE = true, typename T = double,
          cpp::enable_if_t<cpp::is_floating_point_v<T>, int> = 0>
LIBC_ALWAYS_INLINE LIBC_CONSTEXPR NumberPair<T> mul_dd(T a, T b) {
  if constexpr (TargetCpuHasFma<T>::VALUE) {
    return exact_mult(a, b);
  } else {
    using StorageType = typename FPBits<T>::StorageType;
    constexpr StorageType HI_MASK_U =
        ~((StorageType(1) << DefaultSplit<T>::VALUE) - 1);
    LIBC_BIT_CAST_CONSTEXPR_VAR T HI_MASK = cpp::bit_cast<T>(HI_MASK_U);
    // Split a = a_hi + a_lo and b = b_hi + b_lo so a_hi * b_hi is exact:
    T a_hi = fp_and(a, HI_MASK);
    T a_lo = a - a_hi;
    T b_hi = fp_and(b, HI_MASK);
    T b_lo = b - b_hi;
    T p_hh = a_hi * b_hi;
    T p_hl = a_hi * b_lo;
    if constexpr (ACCURATE) {
      // Accurate path: r.hi = a * b, r.lo ~ (a_hi * b_hi - r.hi) +
      // a_hi * b_lo + a_lo * b_hi + a_lo * b_lo.
      T r_hi = a * b;
      T t1 = (p_hh - r_hi) + p_hl;
      T p_lh = a_lo * b_hi;
      T t2 = p_lh + t1;
      T p_ll = a_lo * b_lo;
      T r_lo = p_ll + t2;
      return {r_lo, r_hi};
    } else {
      // Fast path: r.hi = a_hi * b_hi, r.lo ~ a_hi * b_lo + a_lo * b.
      T p_l = a_lo * b;
      return {p_hl + p_l, p_hh};
    }
  }
}

// Accurate double-double division, following Karp-Markstein's trick for
// division, implemented in the CORE-MATH project at:
// https://gitlab.inria.fr/core-math/core-math/-/blob/master/src/binary64/tan/tan.c#L1855
//
// Error bounds:
// Let a = ah + al, b = bh + bl.
// Let r = rh + rl be the approximation of (ah + al) / (bh + bl).
// Then:
//   (ah + al) / (bh + bl) - rh =
// = ((ah - bh * rh) + (al - bl * rh)) / (bh + bl)
// = (1 + O(bl/bh)) * ((ah - bh * rh) + (al - bl * rh)) / bh
// Let q = round(1/bh), then the above expressions are approximately:
// = (1 + O(bl / bh)) * (1 + O(2^-52)) * q * ((ah - bh * rh) + (al - bl * rh))
// So we can compute:
//   rl = q * (ah - bh * rh) + q * (al - bl * rh)
// as accurate as possible, then the error is bounded by:
//   |(ah + al) / (bh + bl) - (rh + rl)| < O(bl/bh) * (2^-52 + al/ah + bl/bh)
template <typename T>
LIBC_INLINE constexpr NumberPair<T> div(const NumberPair<T> &a,
                                        const NumberPair<T> &b) {
  NumberPair<T> r;
  T q = T(1) / b.hi;
  r.hi = a.hi * q;
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(r.hi);

  T e_hi, e_lo;
  if constexpr (TargetCpuHasFma<T>::VALUE) {
    e_hi = fputil::sub_multiply(a.hi, b.hi, r.hi);
    e_lo = fputil::sub_multiply(a.lo, b.lo, r.hi);
  } else {
    NumberPair<T> b_hi_r_hi = fputil::exact_mult(b.hi, -r.hi);
    NumberPair<T> b_lo_r_hi = fputil::exact_mult(b.lo, -r.hi);
    e_hi = (a.hi + b_hi_r_hi.hi) + b_hi_r_hi.lo;
    e_lo = (a.lo + b_lo_r_hi.hi) + b_lo_r_hi.lo;
  }

  r.lo = q * (e_hi + e_lo);
  return r;
}

} // namespace fputil
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_FPUTIL_DOUBLE_DOUBLE_H
