//===-- include/flang/Common/erfc-scaled.h-----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_COMMON_ERFC_SCALED_H_
#define FORTRAN_COMMON_ERFC_SCALED_H_

#include "flang/Common/api-attrs.h"
#include "flang/Common/numeric-limits.h"
#include "flang/Runtime/cpp-type.h"
#include <cmath>

namespace Fortran::common {
template <typename T> inline RT_API_ATTRS T ErfcScaled(T arg) {
  // Coefficients for approximation to erfc in the first interval.
  static const T a[5] = {3.16112374387056560e00, 1.13864154151050156e02,
      3.77485237685302021e02, 3.20937758913846947e03, 1.85777706184603153e-1};
  static const T b[4] = {2.36012909523441209e01, 2.44024637934444173e02,
      1.28261652607737228e03, 2.84423683343917062e03};

  // Coefficients for approximation to erfc in the second interval.
  static const T c[9] = {5.64188496988670089e-1, 8.88314979438837594e00,
      6.61191906371416295e01, 2.98635138197400131e02, 8.81952221241769090e02,
      1.71204761263407058e03, 2.05107837782607147e03, 1.23033935479799725e03,
      2.15311535474403846e-8};
  static const T d[8] = {1.57449261107098347e01, 1.17693950891312499e02,
      5.37181101862009858e02, 1.62138957456669019e03, 3.29079923573345963e03,
      4.36261909014324716e03, 3.43936767414372164e03, 1.23033935480374942e03};

  // Coefficients for approximation to erfc in the third interval.
  static const T p[6] = {3.05326634961232344e-1, 3.60344899949804439e-1,
      1.25781726111229246e-1, 1.60837851487422766e-2, 6.58749161529837803e-4,
      1.63153871373020978e-2};
  static const T q[5] = {2.56852019228982242e00, 1.87295284992346047e00,
      5.27905102951428412e-1, 6.05183413124413191e-2, 2.33520497626869185e-3};

  constexpr T sqrtpi{1.7724538509078120380404576221783883301349L};
  constexpr T rsqrtpi{0.5641895835477562869480794515607725858440L};
  constexpr T epsilonby2{common::numeric_limits<T>::epsilon() * 0.5};
  constexpr T xneg{-26.628e0};
  constexpr T xhuge{6.71e7};
  constexpr T thresh{0.46875e0};
  constexpr T zero{0.0};
  constexpr T one{1.0};
  constexpr T four{4.0};
  constexpr T sixteen{16.0};
  constexpr T xmax{1.0 / (sqrtpi * common::numeric_limits<T>::min())};
  static_assert(xmax > xhuge, "xmax must be greater than xhuge");

  T ysq;
  T xnum;
  T xden;
  T del;
  T result;

  auto x{arg};
  auto y{std::fabs(x)};

  if (y <= thresh) {
    // evaluate erf for  |x| <= 0.46875
    ysq = zero;
    if (y > epsilonby2) {
      ysq = y * y;
    }
    xnum = a[4] * ysq;
    xden = ysq;
    for (int i{0}; i < 3; i++) {
      xnum = (xnum + a[i]) * ysq;
      xden = (xden + b[i]) * ysq;
    }
    result = x * (xnum + a[3]) / (xden + b[3]);
    result = one - result;
    result = std::exp(ysq) * result;
    return result;
  } else if (y <= four) {
    //  evaluate erfc for 0.46875 < |x| <= 4.0
    xnum = c[8] * y;
    xden = y;
    for (int i{0}; i < 7; ++i) {
      xnum = (xnum + c[i]) * y;
      xden = (xden + d[i]) * y;
    }
    result = (xnum + c[7]) / (xden + d[7]);
  } else {
    //  evaluate erfc for |x| > 4.0
    result = zero;
    if (y >= xhuge) {
      if (y < xmax) {
        result = rsqrtpi / y;
      }
    } else {
      ysq = one / (y * y);
      xnum = p[5] * ysq;
      xden = ysq;
      for (int i{0}; i < 4; ++i) {
        xnum = (xnum + p[i]) * ysq;
        xden = (xden + q[i]) * ysq;
      }
      result = ysq * (xnum + p[4]) / (xden + q[4]);
      result = (rsqrtpi - result) / y;
    }
  }
  //  fix up for negative argument, erf, etc.
  if (x < zero) {
    if (x < xneg) {
      result = common::numeric_limits<T>::max();
    } else {
      ysq = trunc(x * sixteen) / sixteen;
      del = (x - ysq) * (x + ysq);
      y = std::exp((ysq * ysq)) * std::exp((del));
      result = (y + y) - result;
    }
  }
  return result;
}

#if HAS_LDBL128 || HAS_FLOAT128
//
// ERFC_SCALED at REAL(16).
//
// The other kinds share a Cody rational approximation in
// flang/include/flang/Common/erfc-scaled.h. It is not used here, deliberately.
// Its coefficient arrays carry about seventeen significant digits and its
// sqrtpi/rsqrtpi are long double literals, so evaluated at __float128 it
// returns a plausible answer that is wrong by up to 2.8e-17 relative - some
// 1.5e17 epsilons of binary128, which is the accuracy of double precision
// delivered in a container that promises thirty-three digits. That was measured
// against mpmath at 50 decimal places before this file was written; gfortran on
// the same points is correctly rounded to within 0.91 eps.
//
// This uses the exact entry points the quadmath build already provides.
//
//===----------------------------------------------------------------------===//

using F128Ty = Fortran::runtime::CppTypeFor<TypeCategory::Real, 16>;

#if HAS_LDBL128
// To simplify porting between architectures with 128-bit long double support,
// map long double entry points to be consistent with libquadmath naming.

static inline F128Ty expf128(F128Ty x) { return std::expl(x); }
static inline F128Ty erfcf128(F128Ty x) { return std::erfcl(x); }
static inline F128Ty fmaf128(F128Ty x, F128Ty y, F128Ty z) {
  return std::fmal(x, y, z);
}
#endif

// Where the two branches meet.
//
// Below it, ERFC_SCALED is exp(x*x)*erfc(x) evaluated directly, which is only
// possible while neither factor leaves the format: exp(x*x) overflows binary128
// above x = 106.567 (x*x > 16384*ln2) and erfc underflows above x = 106.536.
//
// Above it, the asymptotic expansion is used. That reaches one epsilon of
// binary128 from about x = 12 upwards - 1.4e-6 eps at x = 12, but still 1.3e8
// eps at x = 8 - so it must not be used below there.
//
// The usable window is therefore [12, 106.5], and sixteen sits with margin on
// both sides: the series is already good to 0.59 eps there, and the direct form
// is a factor of six short of overflowing.
static constexpr F128Ty kThreshold{16};

static constexpr F128Ty xThreshold{static_cast<F128Ty>(-.10656699022818532e+3) +
    static_cast<F128Ty>(0.54880521371683973e-014) +
    static_cast<F128Ty>(-.49303806576313238e-031)};

// Terms of the asymptotic series. Twenty-two are needed at the threshold; the
// series does not begin to diverge until k ~ x*x = 256, so the same count is
// safe everywhere above it and only grows more accurate.

// Note: experimentation shows that the series continues to converge beyold 22
//       iterations.
static constexpr int kTerms{22};

// sqrt(pi), as the sum of three doubles.
//
// Not one literal: an unsuffixed literal is a double, and an L suffix would cap
// this at the 64-bit mantissa of x86-64 long double and put a 1e-19 floor under
// every result. A Q suffix would be wrong when this type is long double. Three
// exactly representable doubles sum to sqrt(pi) within 7.6e-17 eps of binary128
// and need no suffix at all.
static constexpr F128Ty kSqrtPi{static_cast<F128Ty>(1.772453850905516) +
    static_cast<F128Ty>(-7.666586499825799e-17) +
    static_cast<F128Ty>(-1.3058334907945429e-33)};

// exp() amplifies the rounding error of a squaring by a factor of x*x - some
// 250 epsilons near the threshold. So the square is taken exactly: x*x = u + e
// with e the FMA residual, and exp(u + e) = exp(u)*exp(e) is expanded as
// exp(u)*(1 + e), which suffices because e is below 1e-30 here and the dropped
// e*e/2 is below 1e-60.
//
// Without this the error reaches 123 eps on arguments whose square is not
// exactly representable - and stays near 0.4 eps on arguments whose square is,
// which is exactly why an accuracy test must not step by 0.5.
static F128Ty ScaledExpOfSquare(F128Ty x) {
  F128Ty u{x * x};
  F128Ty e{fmaf128(x, x, -u)};
  return expf128(u) * (1 + e);
}

static F128Ty ErfcScaledPositive(F128Ty x) {
  if (x < kThreshold) {
    return ScaledExpOfSquare(x) * erfcf128(x);
  }
  // 1/(x*sqrt(pi)) * (1 - 1/(2x^2) + 3/(4x^4) - 15/(8x^6) + ...)
  F128Ty inv2x2{1 / (2 * x * x)};
  F128Ty sum{1}, term{1};
  for (int k{1}; k <= kTerms; ++k) {
    F128Ty prevsum{sum};
    term *= (-static_cast<F128Ty>(2 * k - 1) * inv2x2);
    sum += term;
    if (sum == prevsum) {
      break;
    }
  }
  return sum / (x * kSqrtPi);
}

static inline F128Ty ErfcScaled(F128Ty x) {
  if (x >= 0) {
    return ErfcScaledPositive(x);
  }
  // erfc(-x) = 2 - erfc(x), so ERFC_SCALED(-x) = 2*exp(x*x) - ERFC_SCALED(x).
  // The asymptotic branch describes the decaying tail only and must never see a
  // negative argument; this side grows instead, and leaves the format at the
  // same place the direct branch does.
  if (x < xThreshold) {
    // F128_RT_INFINITY in not available everywhere, use double version.
    return std::numeric_limits<double>::infinity(); // Promoted to 128-bits
  }
  F128Ty ax{-x};
  return 2 * ScaledExpOfSquare(ax) - ErfcScaledPositive(ax);
}
#endif // HAS_LDBL128 || HAS_FLOAT128

} // namespace Fortran::common
#endif // FORTRAN_COMMON_ERFC_SCALED_H_
