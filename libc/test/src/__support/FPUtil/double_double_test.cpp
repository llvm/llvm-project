//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for double-double utilities.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/double_double.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/RoundingModeUtils.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::fputil::DoubleDouble;
using LIBC_NAMESPACE::fputil::FloatFloat;
using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
using LIBC_NAMESPACE::fputil::testing::RoundingMode;

class LlvmLibcDoubleDoubleTest : public LIBC_NAMESPACE::testing::FEnvSafeTest {
};

TEST_F(LlvmLibcDoubleDoubleTest, ExactMultDirectedRounding) {
  if constexpr (LIBC_NAMESPACE::TargetCpuHasFma<double>::VALUE) {
    // Exact product: (1 + 2^-52)^2 = (1 + 2^-51) + 2^-104
    //                              = (1 + 3*2^-52) + (-2^-52 + 2^-104).
    auto check_square = [](RoundingMode mode, double expected_hi,
                           double expected_lo) {
      ForceRoundingMode r(mode);
      if (!r.success)
        return;
      double a = 1.0 + 0x1.0p-52;
      LIBC_DO_NOT_OPTIMIZE(a);
      DoubleDouble prod = LIBC_NAMESPACE::fputil::exact_mult(a, a);
      EXPECT_FP_EQ(prod.hi, expected_hi);
      EXPECT_FP_EQ(prod.lo, expected_lo);
    };

    check_square(RoundingMode::Nearest, 1.0 + 0x1.0p-51, 0x1.0p-104);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    check_square(RoundingMode::Upward, 1.0 + 0x1.8p-51,
                 -0x1.0p-52 + 0x1.0p-104);
    check_square(RoundingMode::Downward, 1.0 + 0x1.0p-51, 0x1.0p-104);
    check_square(RoundingMode::TowardZero, 1.0 + 0x1.0p-51, 0x1.0p-104);
#endif

    // Four-way exact_mult + exact_add<false> cancellation pattern (as in
    // sincos, b/586440175):
    //   p0 = (1 + 2^-52) * (1 + 2^-52)   =  1 + 2^-51 + 2^-104
    //   p1 = (1 + 2^-51) * -(1 + 2^-51)  = -1 - 2^-50 - 2^-102
    //   p0 + p1 = -(2^-51 + 1.5 * 2^-103) (exact midpoint in ulp(2^-51))
    //   p2 = (1 + 2^-50) * (1 + 2^-50)   =  1 + 2^-49 + 2^-100
    //   p3 = (1 + 2^-49) * -(1 + 2^-49)  = -1 - 2^-48 - 2^-98
    //   p2 + p3 = -(2^-49 + 3 * 2^-100)  (exact binary64:
    //   -0x1.0000000000006p-49)
    auto check_four_way = [](RoundingMode mode, double expected_s0,
                             double expected_s1) {
      ForceRoundingMode r(mode);
      if (!r.success)
        return;

      double a0 = 1.0 + 0x1.0p-52;
      double b0 = 1.0 + 0x1.0p-52;
      double a1 = 1.0 + 0x1.0p-51;
      double b1 = -(1.0 + 0x1.0p-51);
      double a2 = 1.0 + 0x1.0p-50;
      double b2 = 1.0 + 0x1.0p-50;
      double a3 = 1.0 + 0x1.0p-49;
      double b3 = -(1.0 + 0x1.0p-49);
      LIBC_DO_NOT_OPTIMIZE(a0, b0, a1, b1, a2, b2, a3, b3);

      DoubleDouble p0 = LIBC_NAMESPACE::fputil::exact_mult(a0, b0);
      DoubleDouble p1 = LIBC_NAMESPACE::fputil::exact_mult(a1, b1);
      DoubleDouble p2 = LIBC_NAMESPACE::fputil::exact_mult(a2, b2);
      DoubleDouble p3 = LIBC_NAMESPACE::fputil::exact_mult(a3, b3);

      DoubleDouble s0 = LIBC_NAMESPACE::fputil::exact_add<false>(p0.hi, p1.hi);
      DoubleDouble s1 = LIBC_NAMESPACE::fputil::exact_add<false>(p2.hi, p3.hi);
      s0.lo += p0.lo + p1.lo;
      s1.lo += p2.lo + p3.lo;

      EXPECT_FP_EQ(s0.hi + s0.lo, expected_s0);
      EXPECT_FP_EQ(s1.hi + s1.lo, expected_s1);
    };

    check_four_way(RoundingMode::Nearest, -0x1.0000000000002p-51,
                   -0x1.0000000000006p-49);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    check_four_way(RoundingMode::Upward, -0x1.0000000000001p-51,
                   -0x1.0000000000006p-49);
    check_four_way(RoundingMode::Downward, -0x1.0000000000002p-51,
                   -0x1.0000000000006p-49);
    check_four_way(RoundingMode::TowardZero, -0x1.0000000000001p-51,
                   -0x1.0000000000006p-49);
#endif
  }
}

TEST_F(LlvmLibcDoubleDoubleTest, MulDdAllRoundingModes) {
  constexpr RoundingMode MODES[] = {
      RoundingMode::Nearest,
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      RoundingMode::Upward,
      RoundingMode::Downward,
      RoundingMode::TowardZero,
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  };

  for (RoundingMode mode : MODES) {
    ForceRoundingMode r(mode);
    if (!r.success)
      continue;

    // Half-ULP boundary with 52-bit x 53-bit full-mantissa inputs (same-sign
    // and opposite-sign):
    //   (1 + 2^-51) * (2 - 2^-52) = (2 + 2^-51) + (2^-52 - 2^-103),
    // which is exact for mul_dd<true> for all rounding modes (FMA and non-FMA).
    double a = 1.0 + 0x1.0p-51;
    double b = 0x1.fffffffffffffp0;
    double neg_b = -b;
    LIBC_DO_NOT_OPTIMIZE(a);
    LIBC_DO_NOT_OPTIMIZE(b);
    LIBC_DO_NOT_OPTIMIZE(neg_b);
    DoubleDouble p = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(a, b);
    DoubleDouble err_hi =
        LIBC_NAMESPACE::fputil::exact_add(p.hi, -(2.0 + 0x1.0p-51));
    double residual = (err_hi.hi - 0x1.ffffffffffffcp-53) + err_hi.lo + p.lo;
    EXPECT_TRUE(residual == 0.0);

    DoubleDouble p_neg =
        LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(a, neg_b);
    DoubleDouble err_neg_hi =
        LIBC_NAMESPACE::fputil::exact_add(p_neg.hi, 2.0 + 0x1.0p-51);
    double residual_neg =
        (err_neg_hi.hi + 0x1.ffffffffffffcp-53) + err_neg_hi.lo + p_neg.lo;
    EXPECT_TRUE(residual_neg == 0.0);

    // Full 53-bit x 53-bit mantissas:
    //   (2 - 2^-52)^2 = (4 - 2^-50) + 2^-104.
    // Error is <= 2^-104 * |a * b| = 2^-102 for all rounding modes.
    DoubleDouble sq = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(b, b);
    DoubleDouble sq_diff =
        LIBC_NAMESPACE::fputil::exact_add(sq.hi, -(4.0 - 0x1.0p-50));
    double sq_err = (sq_diff.hi + sq_diff.lo + sq.lo) - 0x1.0p-104;
    EXPECT_TRUE(sq_err >= -0x1.0p-102 && sq_err <= 0x1.0p-102);

    // Fast mul_dd<false> on full-mantissa opposite-sign inputs:
    //   |(a * b) - (r.hi + r.lo)| <= 2^-75 * |a * b|.
    double c = -0x1.5555555555555p0;
    LIBC_DO_NOT_OPTIMIZE(c);
    DoubleDouble ref = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(b, c);
    DoubleDouble fast =
        LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/false>(b, c);
    DoubleDouble d_hi = LIBC_NAMESPACE::fputil::exact_add(fast.hi, -ref.hi);
    double fast_err = (d_hi.hi + d_hi.lo) + (fast.lo - ref.lo);
    EXPECT_TRUE(fast_err >= -0x1.0p-73 && fast_err <= 0x1.0p-73);

    // Single-precision mul_dd: exact for ACCURATE=true and <= 2^-33 * |a * b|
    // for ACCURATE=false on full 24-bit mantissas (same- and opposite-sign).
    float fa = 0x1.fffffep0f;
    float fb = -0x1.555556p0f;
    LIBC_DO_NOT_OPTIMIZE(fa);
    LIBC_DO_NOT_OPTIMIZE(fb);

    auto fsq = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(fa, fa);
    double fsq_exact = static_cast<double>(fa) * static_cast<double>(fa);
    EXPECT_TRUE((static_cast<double>(fsq.hi) - fsq_exact) +
                    static_cast<double>(fsq.lo) ==
                0.0);

    auto fneg = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(fa, fb);
    double fneg_exact = static_cast<double>(fa) * static_cast<double>(fb);
    EXPECT_TRUE((static_cast<double>(fneg.hi) - fneg_exact) +
                    static_cast<double>(fneg.lo) ==
                0.0);

    auto ffast = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/false>(fa, fb);
    double ffast_err = (static_cast<double>(ffast.hi) - fneg_exact) +
                       static_cast<double>(ffast.lo);
    double ffast_bound = -fneg_exact * 0x1.0p-33;
    EXPECT_TRUE(ffast_err >= -ffast_bound && ffast_err <= ffast_bound);
  }
}

TEST_F(LlvmLibcDoubleDoubleTest, DivFloatAndDouble) {
  constexpr RoundingMode MODES[] = {
      RoundingMode::Nearest,
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      RoundingMode::Upward,
      RoundingMode::Downward,
      RoundingMode::TowardZero,
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  };

  auto check_div_double = [&](DoubleDouble a, DoubleDouble b,
                              DoubleDouble expected, double tol) {
    for (RoundingMode mode : MODES) {
      ForceRoundingMode r(mode);
      if (!r.success)
        continue;
      LIBC_DO_NOT_OPTIMIZE(a.hi);
      LIBC_DO_NOT_OPTIMIZE(a.lo);
      LIBC_DO_NOT_OPTIMIZE(b.hi);
      LIBC_DO_NOT_OPTIMIZE(b.lo);
      DoubleDouble q = LIBC_NAMESPACE::fputil::div(a, b);
      // Compare (q.hi + q.lo) against (expected.hi + expected.lo).
      double diff_hi = q.hi - expected.hi;
      double diff_lo = q.lo - expected.lo;
      double err = diff_hi + diff_lo;
      if (err < 0.0)
        err = -err;
      EXPECT_TRUE(err < tol);
    }
  };

  auto check_div_float = [&](FloatFloat a, FloatFloat b, FloatFloat expected,
                             float tol) {
    for (RoundingMode mode : MODES) {
      ForceRoundingMode r(mode);
      if (!r.success)
        continue;
      LIBC_DO_NOT_OPTIMIZE(a.hi);
      LIBC_DO_NOT_OPTIMIZE(a.lo);
      LIBC_DO_NOT_OPTIMIZE(b.hi);
      LIBC_DO_NOT_OPTIMIZE(b.lo);
      FloatFloat q = LIBC_NAMESPACE::fputil::div(a, b);
      float diff_hi = q.hi - expected.hi;
      float diff_lo = q.lo - expected.lo;
      float err = diff_hi + diff_lo;
      if (err < 0.0f)
        err = -err;
      EXPECT_TRUE(err < tol);
    }
  };

  // Full-mantissa inputs with same-sign and opposite-sign low limbs.
  check_div_double({0x1.1a62633145c07p-53, 0x1.921fb54442d18p+1},
                   {0x1.4d57ee2b1013ap-53, 0x1.5bf0a8b145769p+1},
                   {-0x1.023c476cc3361p-56, 0x1.27ddbf6271dbep+0}, 0x1.0p-98);
  check_div_double({-0x1.23456789abcdep-55, 0x1.fedcba9876543p+0},
                   {0x1.fedcba9876543p-55, 0x1.123456789abcdp+0},
                   {-0x1.f942beaee7640p-55, 0x1.dcf230dcf230fp+0}, 0x1.0p-98);
  check_div_double({-0x1.fffffffffffffp-54, -0x1.fffffffffffffp+0},
                   {-0x1.0000000000001p-54, 0x1.0000000000001p+0},
                   {-0x1.bfffffffffffep-104, -0x1.ffffffffffffep+0}, 0x1.0p-98);

  check_div_float({-0x1.777a5cp-24f, 0x1.921fb6p+1f},
                  {0x1.628afep-24f, 0x1.5bf0a8p+1f},
                  {-0x1.3b1c56p-25f, 0x1.27ddc0p+0f}, 0x1.0p-40f);
  check_div_float({-0x1.234568p-26f, 0x1.fedcbap+0f},
                  {0x1.fedcbap-26f, 0x1.123456p+0f},
                  {-0x1.bf1c2ep-32f, 0x1.dcf230p+0f}, 0x1.0p-40f);
  check_div_float({-0x1.fffffep-25f, -0x1.fffffep+0f},
                  {-0x1.000002p-25f, 0x1.000002p+0f},
                  {-0x1.bffffcp-46f, -0x1.fffffcp+0f}, 0x1.0p-40f);
}
