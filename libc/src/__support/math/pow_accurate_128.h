//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// 128-bit accurate path for double-precision pow(x, y).
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATH_POW_ACCURATE_128_H
#define LLVM_LIBC_SRC___SUPPORT_MATH_POW_ACCURATE_128_H

#include "hdr/errno_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/CPP/optional.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/dyadic_float.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/is_integer.h"
#include "src/__support/FPUtil/sqrt.h"
#include "src/__support/big_int.h"
#include "src/__support/frac128.h"
#include "src/__support/frac64.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/exp2_accurate_128.h"
#include "src/__support/math/exp_utils.h"
#include "src/__support/math/pow_accurate_256.h"
#include "src/__support/math/pow_utils.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {
namespace math {
namespace pow_internal {

using DFloat128 = typename fputil::DyadicFloat<128>;

// Evaluate log2(|x|) in 128-bit precision using 2-step integer range reduction:
//   |x| = 2^x_e * (1 + x_mant * 2^-52)
//   log2(|x|) = x_e + (-log2(r1)) + (-log2(r2)) + log2(1 + dx)
// where log2(1 + dx) = 2 * dx * P(dx) is evaluated with a degree-15 polynomial
// using 2-tier Horner (Frac64 for degrees 8..15, Frac128 for degrees 0..7).
//
// Input expectations:
//   - x_e: integer exponent in [-1074, 1023].
//   - x_mant: 52-bit fractional mantissa (< 2^52).
LIBC_COLD LIBC_INLINE DFloat128 log2_f128(int x_e, uint64_t x_mant) {
  if (LIBC_UNLIKELY(x_mant == 0))
    return df_from_int<128>(x_e);

  // 2-step integer range reduction:
  //   r1 * r2 * (1 + x_mant * 2^-52) = 1 + dx, with |dx| <= 131 / 32768.
  unsigned idx1 = 0;
  int k2 = 0;
  int64_t dx_int = log2_range_reduce(x_mant, idx1, k2); // lsb = 2^-65
  bool dx_is_neg = (dx_int < 0);
  uint64_t abs_dx =
      static_cast<uint64_t>(dx_is_neg ? -dx_int : dx_int); // lsb = 2^-65

  Frac64 y64(abs_dx >> 1);                // lsb = 2^-64
  Frac128 y({abs_dx << 63, abs_dx >> 1}); // lsb = 2^-128

  // Step 1: 64-bit evaluation for degrees 8..15 (|dx|^8 < 2^-63.7):
  Frac64 p64 = LOG2_POLY_128[7].to_frac64(); // lsb = 2^-64
  LIBC_LOOP_NOUNROLL
  for (int k = 6; k >= 0; --k) {
    Frac64 py = p64 * y64;
    Frac64 c = LOG2_POLY_128[k].to_frac64();
    p64 = dx_is_neg ? (c + py) : (c - py); // lsb = 2^-64
  }

  // Step 2: 128-bit evaluation for degrees 0..7:
  Frac128 p({0, p64.val[0]}); // lsb = 2^-128
  LIBC_LOOP_NOUNROLL
  for (int k = 7; k >= 0; --k) {
    Frac128 py = p * y;
    Frac128 c = LOG2_POLY_256[k].to_frac128();
    p = dx_is_neg ? (c + py) : (c - py); // lsb = 2^-128
  }

  // Normalize abs_dx before multiplying by p so near-1 inputs (where
  // x_e - log2(r1 * r2) == 0) retain full 128-bit precision:
  int lz = cpp::countl_zero(abs_dx);
  uint64_t norm_dx = abs_dx << lz;                  // lsb = 2^-(65 + lz)
  Frac128 norm_log2_1p = Frac128({0, norm_dx}) * p; // lsb = 2^-(128 + lz)
  if (LIBC_UNLIKELY((x_e == 0 && idx1 == 0 && k2 == 0) ||
                    (x_e == -1 && idx1 == 16 && k2 == 0))) {
    return df_norm_1bit<128>(dx_is_neg ? Sign::NEG : Sign::POS, -128 - lz,
                             UInt<128>(norm_log2_1p.val));
  }

  // Combine x_e + (-log2(r1) - log2(r2)) + log2(1 + dx):
  Frac128 log2_1p = norm_log2_1p >> static_cast<size_t>(lz + 1); // lsb = 2^-127
  Frac128 log2_rd = LOG2_R1_FRAC256[idx1].to_frac128() +
                    LOG2_R2_FRAC256[k2 + 4].to_frac128(); // lsb = 2^-127
  Frac128 log2_m =
      dx_is_neg ? (log2_rd - log2_1p) : (log2_rd + log2_1p); // lsb = 2^-127

  return combine_log2_df<128>(x_e, UInt<128>(log2_m.val));
}

// Check whether |x|^y is an exact 54-bit rounding boundary (either an exact
// 53-bit double or an exact halfway midpoint), i.e.:
//   |x|^y = exact_m * 2^exact_exp
// with odd integer exact_m < 2^54 and integer exact_exp.
//
// Reference:
//   Lauter, C. and Lefevre, V., "Rounding Boundary Cases for Values of the
//   Exponential and Power Functions," IEEE Trans. Comput. 58(8):1063-1074.
//
// Two cases can produce an exact 54-bit boundary:
//   1. |x| = 2^x_e: |x|^y = 2^(x_e * y) is exact iff x_e * y is an integer.
//   2. |x| = m * 2^e, y = n * 2^f (odd m >= 3, odd n >= 1):
//      |x|^y = (m^(2^f))^n * 2^(e * y) is an exact 54-bit boundary iff:
//        - 2^-5 <= y <= 35, n <= 35, and f >= -5,
//        - e * y is an integer,
//        - when f < 0, m^(2^f) is an integer (checked via -f square roots),
//        - (m^(2^f))^n < 2^54.
//
// Input expectations:
//   - x_e, x_mant: normalized |x| = 2^x_e * (1 + x_mant * 2^-52), with
//     x_e in [-1074, 1023] and x_mant < 2^52.
//   - y: finite non-zero double with |x_e * y| < 2^31 when x_mant == 0.
//
// On success, returns true and writes exact_m and exact_exp.
LIBC_COLD LIBC_NOINLINE LIBC_INLINE bool
is_exact_rounding_boundary(int x_e, uint64_t x_mant, double y,
                           uint64_t &exact_m, int &exact_exp) {
  // Case 1: |x| = 2^x_e.
  if (x_mant == 0) {
    fputil::DoubleDouble ey =
        fputil::mul_dd</*ACCURATE=*/true>(static_cast<double>(x_e), y);
    if (ey.lo == 0.0 && fputil::is_integer(ey.hi)) {
      exact_m = 1;
      exact_exp = static_cast<int>(ey.hi);
      return true;
    }
    return false;
  }

  // Case 2: |x| is not a power of 2 (requires y in [2^-5, 35]).
  if (y < 0x1.0p-5 || y > 35.0)
    return false;

  // Decompose y = n * 2^f with n odd:
  FPBits ybits(y);
  uint64_t y_mant = ybits.get_mantissa() | (1ULL << FPBits::FRACTION_LEN);
  int tz_y = cpp::countr_zero(y_mant);
  uint64_t n = y_mant >> tz_y;
  int f = ybits.get_exponent() - static_cast<int>(FPBits::FRACTION_LEN) + tz_y;
  if (n > 35 || f < -5)
    return false;

  // Decompose |x| = cur * 2^e with cur odd >= 3:
  uint64_t full_x_mant = x_mant | (1ULL << FPBits::FRACTION_LEN);
  int tz_x = cpp::countr_zero(full_x_mant);
  uint64_t cur = full_x_mant >> tz_x;
  int e = x_e - static_cast<int>(FPBits::FRACTION_LEN) + tz_x;

  // Compute root base cur^(2^f) (when f < 0), integer power exp_int, and
  // resulting binary exponent cand_exp = e * y:
  int exp_int = 0;
  int cand_exp = 0;
  if (f < 0) {
    // Non-integer y = n / 2^shift with shift = -f in [1, 5]:
    // since n is odd, e * y is an integer iff 2^shift divides e.
    int shift = -f;
    if ((static_cast<uint32_t>(e) & ((1U << shift) - 1U)) != 0U)
      return false;

    // Check if cur^(2^f) is an integer by taking repeated square roots:
    LIBC_LOOP_NOUNROLL
    for (int i = 0; i < shift; ++i) {
      uint64_t s =
          static_cast<uint64_t>(fputil::sqrt<double>(static_cast<double>(cur)));
      if (s * s != cur)
        return false;
      cur = s;
    }
    exp_int = static_cast<int>(n);
    cand_exp = (e >> shift) * exp_int;
  } else {
    exp_int = static_cast<int>(n) << f;
    cand_exp = e * exp_int;
  }

  // Since cur >= 3 is odd, cur > 2^(63 - clz(cur)), so cur^exp_int > 2^54
  // whenever (63 - clz(cur)) * exp_int >= 54. This also ensures res * cur
  // cannot overflow uint64_t in the powering loop below.
  if ((63 - cpp::countl_zero(cur)) * exp_int >= 54)
    return false;

  // Evaluate res = cur^exp_int and reject if res > 2^54:
  uint64_t res = 1;
  LIBC_LOOP_NOUNROLL
  for (int i = 0; i < exp_int; ++i) {
    res *= cur;
    if (res > (1ULL << 54))
      return false;
  }
  exact_m = res;
  exact_exp = cand_exp;
  return true;
}

// Accurate evaluation of (-1)^is_neg * |x|^y in 128-bit precision, falling
// back to exact boundary detection or 256-bit evaluation near 54-bit rounding
// boundaries.
//
// Input expectations:
//   - y: finite normal double with Y_LOWER_BOUND < |y| < Y_UPPER_BOUND.
//   - is_neg: output sign (true for negative).
//   - x_e, x_mant: normalized |x| = 2^x_e * (1 + x_mant * 2^-52), with
//     x_e in [-1074, 1023] and x_mant < 2^52.
LIBC_COLD LIBC_NOINLINE LIBC_INLINE double
pow_accurate(double y, bool is_neg, int x_e, uint64_t x_mant) {
  if (LIBC_UNLIKELY(x_e == 0 && x_mant == 0))
    return is_neg ? -1.0 : 1.0;

  Sign out_sign = is_neg ? Sign::NEG : Sign::POS;
  FPBits ybits(y);
  int exp_y = ybits.get_exponent();
  uint64_t mant_y = (ybits.get_mantissa() | (1ULL << 52)) << 11;

  // Compute z = y * log2(|x|) in 128-bit precision:
  DFloat128 log2_x = log2_f128(x_e, x_mant);
  uint64_t z_hi = mul_uint64(log2_x.mantissa, mant_y);
  uint64_t z_lo = log2_x.mantissa.val[0];

  DFloat128 z;
  z.sign = (ybits.sign() == log2_x.sign) ? Sign::POS : Sign::NEG;
  z.exponent = log2_x.exponent + exp_y + 1;
  z.mantissa = UInt<128>({log2_x.mantissa.val[1], z_hi});

  // 2^1025 > max normal double; 2^-1076 < min subnormal double.
  int msb = static_cast<int>(z_hi >> 63);
  int z_exp = z.exponent + 126 + msb;
  if (LIBC_UNLIKELY(z_exp >= 10)) {
    uint64_t int_z = (z_exp > 10) ? 2048 : (z_hi >> (52 + msb));
    if (!z.sign.is_neg() && int_z >= 1025)
      return fputil::set_overflow<double>(out_sign);
    if (z.sign.is_neg() && int_z >= 1076)
      return fputil::set_underflow<double>(out_sign);
  }

  // For 0 < |z| < 2^-54, |x|^y is strictly in (1 - 2^-54, 1 + 2^-53) \ {1}.
  DFloat128 r;
  if (LIBC_UNLIKELY(z_exp <= -55)) {
    r.sign = out_sign;
    if (z.sign.is_neg()) {
      r.exponent = -128;
      r.mantissa = UInt<128>({~0ULL, ~0ULL});
    } else {
      r.exponent = -127;
      r.mantissa = UInt<128>({1ULL, 1ULL << 63});
    }
    return static_cast<double>(r);
  }

  // Compute r ~ (-1)^is_neg * 2^z in 128-bit precision:
  r = double_eval::exp2_df128(z, z_lo);
  r.sign = out_sign;

  int unbiased_exp = r.exponent + 127;
  if (LIBC_UNLIKELY(unbiased_exp >= 1024))
    return fputil::set_overflow<double>(out_sign);

  // Check if r is close to a 54-bit rounding boundary (either an exact 53-bit
  // double or an exact halfway midpoint):
  // For normal outputs (unbiased_exp >= -1022), the leading 54 bits occupy
  // bits [127:74] of r.mantissa, and a 54-bit boundary has bits [73:0] == 0.
  // Extract frac_hi = r.mantissa[73:10] (1 unit = 2^10 in r.mantissa).
  // The 128-bit evaluation error in r.mantissa is bounded by:
  //   32 * |y| + 2^13 < 2^(exp_y + 6) + 2^13
  //                   <= (8 + 2^max(exp_y - 4, 0)) * 2^10 = eps10 * 2^10.
  // Checking (frac_hi + eps10) < 2 * eps10 tests both sides of the boundary
  // via unsigned wraparound.
  bool is_boundary_candidate = true;
  if (LIBC_LIKELY(unbiased_exp >= -1022)) {
    uint64_t frac_hi = (r.mantissa.val[1] << 54) | (r.mantissa.val[0] >> 10);
    int shift_e = (exp_y > 4) ? (exp_y - 4) : 0;
    uint64_t eps10 = 8ULL + (1ULL << shift_e);
    is_boundary_candidate = (frac_hi + eps10) < (eps10 << 1);
  }

  // Resolve boundary candidates via exact boundary detection or 256-bit path:
  if (LIBC_UNLIKELY(is_boundary_candidate)) {
    uint64_t exact_m = 0;
    int exact_exp = 0;
    if (is_exact_rounding_boundary(x_e, x_mant, y, exact_m, exact_exp)) {
      int l = 64 - cpp::countl_zero(exact_m);
      r.exponent = exact_exp + l - 128;
      r.mantissa = UInt<128>({0, exact_m << (64 - l)});
    } else {
      r = pow_accurate_256(ybits.sign(), exp_y, mant_y, is_neg, x_e, x_mant);
    }
  }

  // Final overflow check and rounding to double:
  if (LIBC_UNLIKELY(r.exponent + 127 >= 1024))
    return fputil::set_overflow<double>(out_sign);
  double res = static_cast<double>(r);
  if (LIBC_UNLIKELY(FPBits(res).is_inf()))
    return fputil::set_overflow<double>(out_sign);
  return res;
}

// Cold path for scaling and rounding:
//   2^hi * (r_hi + r_lo) ~ (-1)^is_neg * |x|^y
// when the result may be subnormal (hi <= -1022). Falls back to 128-bit
// evaluation pow_accurate if Ziv's denormal rounding test fails.
//
// Input expectations:
//   - y: finite normal double with Y_LOWER_BOUND < |y| < Y_UPPER_BOUND.
//   - e_x, x_mant: normalized |x| = 2^e_x * (1 + x_mant * 2^-52), with exact
//     integer e_x in [-1074, 1023] and x_mant < 2^52.
//   - hi: integer exponent in [-1076, -1022].
//   - r_hi, lo_u: high part and upper-bounded low part (r_lo + err_r) of
//     (-1)^is_neg * 2^(idx_y / 2^7) * exp(u), with |r_hi| in [0.5, 2).
//   - err_r: Ziv error bound on r_hi + r_lo.
//   - is_neg: output sign (true iff r_hi < 0).
LIBC_COLD LIBC_INLINE double pow_denorm(double y, double e_x, uint64_t x_mant,
                                        int hi, double r_hi, double lo_u,
                                        double err_r, bool is_neg) {
  // Exact subnormal power of 2 when |x| = 2^e_x:
  if (auto exact = try_exact_subnormal_pow2(y, e_x, x_mant, is_neg);
      LIBC_UNLIKELY(exact.has_value()))
    return exact.value();

  // Denormal Ziv rounding test:
  double lo_mid = lo_u - err_r;
  if (auto r_denorm = ziv_test_denorm(hi, r_hi, lo_mid, err_r, is_neg);
      LIBC_LIKELY(r_denorm.has_value())) {
    double res = r_denorm.value();

    // Result rounded up to normal range (>= 2^-1022); no underflow.
    if (LIBC_UNLIKELY(FPBits(res).is_normal()))
      return res;

    // Exact subnormal results (x_mant != 0, 0 < y <= 35, exact_exp >= -1074)
    // should not raise underflow or set ERANGE.
    if (LIBC_UNLIKELY(x_mant != 0 && y > 0.0 && y <= 35.0)) {
      int e_x_int = static_cast<int>(e_x);
      uint64_t exact_m = 0;
      int exact_exp = 0;
      bool is_boundary =
          is_exact_rounding_boundary(e_x_int, x_mant, y, exact_m, exact_exp);
      if (is_boundary && exact_exp >= -1074)
        return res;
    }

    // Inexact denormal or zero result: signal underflow and ERANGE.
    fputil::set_errno_if_required(ERANGE);
    fputil::raise_underflow_except_if_required<double>();
    return res;
  }

  int e_x_int = static_cast<int>(e_x);
  return pow_accurate(y, is_neg, e_x_int, x_mant);
}

} // namespace pow_internal
} // namespace math
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATH_POW_ACCURATE_128_H
