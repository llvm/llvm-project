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

// Bitmask split clearing the lowest N significand bits of `a` via fp_and:
//   r.hi + r.lo = a is exact for all rounding modes
//   r.hi has at most (prec(T) - N) significant bits
//   r.lo has at most N significant bits with the same sign as `a` (or 0)
// Unlike Veltkamp's split, bit_split does not overflow near the max exponent.
template <size_t N, typename T>
LIBC_INLINE constexpr cpp::enable_if_t<cpp::is_floating_point_v<T>,
                                       NumberPair<T>>
bit_split(T a) {
  using Bits = FPBits<T>;
  using StorageType = typename Bits::StorageType;
  static_assert(N > 0 && N < Bits::FRACTION_LEN,
                "N must be in (0, FRACTION_LEN)");
  constexpr StorageType MASK =
      static_cast<StorageType>(~((StorageType(1) << N) - StorageType(1)));
  T mask_fp = Bits(MASK).get_val();
  T hi = fp_and(a, mask_fp);
  T lo = a - hi;
  return {lo, hi};
}

template <typename T>
LIBC_INLINE constexpr cpp::enable_if_t<cpp::is_floating_point_v<T>,
                                       NumberPair<T>>
bit_split(T a) {
  return bit_split<DefaultSplit<T>::VALUE>(a);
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
  if constexpr (TargetCpuHasFma<T>::VALUE) {
    if (!cpp::is_constant_evaluated()) {
      NumberPair<T> r;
      r.hi = a * b;
      // Prevent `-r.hi` inside `multiply_sub` from being rewritten into
      // `a * (-b)` when `a * b` is duplicated (e.g. by SLP vectorization),
      // which breaks directed rounding modes (`RU(a * (-b)) != -RU(a * b)`).
      LIBC_DO_NOT_OPTIMIZE_ROUNDING(r.hi);
      r.lo = fputil::multiply_sub(a, b, r.hi);
      return r;
    }
  }
  if (cpp::is_constant_evaluated()) {
    // Prescale extreme operands so Veltkamp split does not overflow or
    // underflow in constant evaluation when the product a * b fits in T.
    using Bits = FPBits<T>;
    using StorageType = typename Bits::StorageType;
    constexpr int S = Bits::FRACTION_LEN + 2;
    auto pow2 = [](int biased_exp) -> T {
      return Bits(static_cast<StorageType>(biased_exp) << Bits::FRACTION_LEN)
          .get_val();
    };
    const T HI_THRESH = pow2(Bits::MAX_BIASED_EXPONENT - 1 - S);
    const T LO_THRESH = pow2(1 + S);
    const T SCALE_DOWN = pow2(Bits::EXP_BIAS - S);
    const T SCALE_UP = pow2(Bits::EXP_BIAS + S);
    auto abs_val = [](T x) -> T { return x < T(0) ? -x : x; };

    int scale = 0;
    T aa = abs_val(a);
    if (aa >= HI_THRESH) {
      a *= SCALE_DOWN;
      scale += 1;
    } else if (aa < LO_THRESH) {
      a *= SCALE_UP;
      scale -= 1;
    }
    T ab = abs_val(b);
    if (ab >= HI_THRESH) {
      b *= SCALE_DOWN;
      scale += 1;
    } else if (ab < LO_THRESH) {
      b *= SCALE_UP;
      scale -= 1;
    }
    NumberPair<T> as = split(a);
    NumberPair<T> r = exact_mult<T, SPLIT_B>(as, a, b);
    if (scale > 0) {
      for (int i = 0; i < scale; ++i) {
        r.hi *= SCALE_UP;
        r.lo *= SCALE_UP;
      }
    } else if (scale < 0) {
      for (int i = 0; i < -scale; ++i) {
        r.hi *= SCALE_DOWN;
        r.lo *= SCALE_DOWN;
      }
    }
    return r;
  }
  // Dekker's Product.
  NumberPair<T> as = split(a);
  return exact_mult<T, SPLIT_B>(as, a, b);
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

// Compute a * b ~ r.hi + r.lo using bit_split when FMA is not available
// (does not overflow in split). Assuming no overflow or underflow, without FMA:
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
LIBC_ALWAYS_INLINE constexpr NumberPair<T> mul_dd(T a, T b) {
  if constexpr (TargetCpuHasFma<T>::VALUE) {
    if (!cpp::is_constant_evaluated())
      return exact_mult(a, b);
  }
  // Split a = as.hi + as.lo and b = bs.hi + bs.lo so as.hi * bs.hi is exact:
  NumberPair<T> as = bit_split(a);
  NumberPair<T> bs = bit_split(b);
  T p_hh = as.hi * bs.hi;
  T p_hl = as.hi * bs.lo;
  if constexpr (ACCURATE) {
    // Accurate path: r.hi = a * b, r.lo ~ (as.hi * bs.hi - r.hi) +
    // as.hi * bs.lo + as.lo * bs.hi + as.lo * bs.lo.
    T r_hi = a * b;
    T t1 = p_hh - r_hi;
    T t2 = p_hl + t1;
    T p_lh = as.lo * bs.hi;
    T t3 = p_lh + t2;
    T p_ll = as.lo * bs.lo;
    T r_lo = p_ll + t3;
    return {r_lo, r_hi};
  } else {
    // Fast path: r.hi = as.hi * bs.hi, r.lo ~ as.hi * bs.lo + as.lo * b.
    T p_l = as.lo * b;
    return {p_hl + p_l, p_hh};
  }
}

namespace internal {

// Compute residual e_hi ~ a_hi - b_hi * r_hi where r_hi = round(a_hi * q) and
// q = round(1 / b_hi).
template <bool ACCURATE, typename T>
LIBC_INLINE constexpr T div_rem_hi(T a_hi, T b_hi, T r_hi) {
  if constexpr (TargetCpuHasFma<T>::VALUE) {
    if (!cpp::is_constant_evaluated())
      return fputil::sub_multiply(a_hi, b_hi, r_hi);
  }
  if constexpr (ACCURATE) {
    NumberPair<T> b_hi_r_hi = fputil::mul_dd</*ACCURATE=*/true>(b_hi, -r_hi);
    T t = a_hi + b_hi_r_hi.hi;
    return t + b_hi_r_hi.lo;
  } else {
    NumberPair<T> bs = fputil::bit_split(b_hi);
    NumberPair<T> rs = fputil::bit_split(r_hi);
    T p_hh = bs.hi * rs.hi;
    T p_hl = bs.hi * rs.lo;
    T p_lh = bs.lo * rs.hi;
    T p_ll = bs.lo * rs.lo;
    T e1 = a_hi - p_hh;
    T e2 = e1 - p_hl;
    T e3 = e2 - p_lh;
    return e3 - p_ll;
  }
}

} // namespace internal

// Accurate double-double / float-float division, following Karp-Markstein's
// trick for division, implemented in the CORE-MATH project at:
// https://gitlab.inria.fr/core-math/core-math/-/blob/master/src/binary64/tan/tan.c#L1855
//
// Assuming no overflow or underflow, |a.lo| <= ulp(a.hi), and
// |b.lo| <= ulp(b.hi), let:
//   q    = round(1 / b.hi)
//   r.hi = round(a.hi * q)
//   r.lo = round(q * ((a.hi - b.hi * r.hi) + (a.lo - b.lo * r.hi)))
// Relative error bounds for all rounding modes:
//   FMA or ACCURATE == true:
//     double: < 2^-99  (< 2^-100 in RN)
//     float:  < 2^-41  (< 2^-42  in RN)
//   non-FMA with ACCURATE == false (faster direct subtraction):
//     double: < 2^-77  (< 2^-100 in RN)
//     float:  < 2^-34  (< 2^-42  in RN)
template <bool ACCURATE = true, typename T>
LIBC_INLINE constexpr NumberPair<T> div(T a, const NumberPair<T> &b) {
  T q = T(1) / b.hi;
  T r_hi = a * q;
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(r_hi);
  T e_hi = internal::div_rem_hi<ACCURATE>(a, b.hi, r_hi);
  T e_lo = -b.lo * r_hi;
  T e_sum = e_hi + e_lo;
  T r_lo = q * e_sum;
  return {r_lo, r_hi};
}

template <bool ACCURATE = true, typename T>
LIBC_INLINE constexpr NumberPair<T> div(const NumberPair<T> &a,
                                        const NumberPair<T> &b) {
  T q = T(1) / b.hi;
  T r_hi = a.hi * q;
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(r_hi);
  T e_hi = internal::div_rem_hi<ACCURATE>(a.hi, b.hi, r_hi);
  T e_lo = T(0);
  if constexpr (TargetCpuHasFma<T>::VALUE) {
    e_lo = fputil::sub_multiply(a.lo, b.lo, r_hi);
  } else {
    T b_lo_r_hi = b.lo * r_hi;
    e_lo = a.lo - b_lo_r_hi;
  }
  T e_sum = e_hi + e_lo;
  T r_lo = q * e_sum;
  return {r_lo, r_hi};
}

} // namespace fputil
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_FPUTIL_DOUBLE_DOUBLE_H
