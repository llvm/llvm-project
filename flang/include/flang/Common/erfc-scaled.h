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

// ErfcScaledQuad() quad-precision implementation.

template <typename T, typename Ops> inline T ErfcScaledQuad(T x) {
  // Where the two branches meet.
  //
  // Below it, ERFC_SCALED is exp(x*x)*erfc(x) evaluated directly, which is only
  // possible while neither factor leaves the format: exp(x*x) overflows
  // binary128 above x = 106.567 (x*x > 16384*ln2) and erfc underflows above x =
  // 106.536.
  //
  // Above it, the asymptotic expansion is used. That reaches one epsilon of
  // binary128 from about x = 12 upwards - 1.4e-6 eps at x = 12, but still 1.3e8
  // eps at x = 8 - so it must not be used below there.
  //
  // The usable window is therefore [12, 106.5], and sixteen sits with margin on
  // both sides: the series is already good to 0.59 eps there, and the direct
  // form is a factor of six short of overflowing.
  constexpr T kDirectThreshold{16};
  constexpr T kLeadingTermThreshold{0x1p64};
  // at the direct-to-asymptotic switch, the next term is below one epsilon.
  // Terms of the asymptotic series. Twenty-two are needed at the threshold; the
  // series does not begin to diverge until k ~ x*x = 256, so the same count is
  // safe everywhere above it and only grows more accurate.

  // Note: experimentation shows that the series continues to converge beyond 22
  //       iterations.
  constexpr int kTerms{22};

  // Express kNegativeThreshold and sqrt(pi), as the sum of three doubles.
  //
  // Not one literal: an unsuffixed literal is a double, and an L suffix would
  // cap this at the 64-bit mantissa of x86-64 long double and put a 1e-19 floor
  // under every result. A Q suffix would be wrong when this type is long
  // double. Three exactly representable doubles sum to sqrt(pi) within 7.6e-17
  // eps of binary128 and need no suffix at all.
  constexpr T kNegativeThreshold{static_cast<T>(-.10656699022818532e+3) +
      static_cast<T>(0.54880521371683973e-014) +
      static_cast<T>(-.49303806576313238e-031)};

  constexpr T kSqrtPi{static_cast<T>(1.772453850905516) +
      static_cast<T>(-7.666586499825799e-17) +
      static_cast<T>(-1.3058334907945429e-33)};

  auto scaledExpOfSquare = [](T a) {
    // exp() amplifies the rounding error of a squaring by a factor of x*x -
    // some 250 epsilons near the threshold. So the square is taken exactly: x*x
    // = u + e with e the FMA residual, and exp(u + e) = exp(u)*exp(e) is
    // expanded as exp(u)*(1 + e), which suffices because e is below 1e-30 here
    // and the dropped e*e/2 is below 1e-60.
    //
    // Without this the error reaches 123 eps on arguments whose square is not
    // exactly representable - and stays near 0.4 eps on arguments whose square
    // is, which is exactly why an accuracy test must not step by 0.5.
    const T u{a * a};
    const T e{Ops::fma(a, a, -u)};
    return Ops::exp(u) * (1 + e);
  };

  auto positive = [&](T a) {
    if (a < kDirectThreshold) {
      return scaledExpOfSquare(a) * Ops::erfc(a);
    }

    // erfcx(a) ~ (1 - 1/(2*a^2) + 3/(4*a^4) - ...) / (a*sqrt(pi)).
    // at a >= 2^64 the first omitted correction is at most 2^-129.
    // avoid squaring a in that range.
    T sum{1};
    if (a < kLeadingTermThreshold) {
      const T inv2x2{1 / (2 * a * a)};
      T term{1};

      for (int k{1}; k <= kTerms; ++k) {
        const T prevSum{sum};
        term *= -static_cast<T>(2 * k - 1) * inv2x2;
        sum += term;
        if (sum == prevSum) {
          break;
        }
      }
    }
    return (sum / kSqrtPi) / a;
  };

  if (x >= 0) {
    return positive(x);
  }

  if (x < kNegativeThreshold) {
    return static_cast<T>(common::numeric_limits<double>::infinity());
  }

  // erfcx(-a) = 2*exp(a*a) - erfcx(a) for a >= 0.
  const T ax{-x};
  return 2 * scaledExpOfSquare(ax) - positive(ax);
}

} // namespace Fortran::common
#endif // FORTRAN_COMMON_ERFC_SCALED_H_
