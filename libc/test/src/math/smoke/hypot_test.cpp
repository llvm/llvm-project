//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke tests for hypot.
///
//===----------------------------------------------------------------------===//

#include "HypotTest.h"

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/hypot.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/hypot_double_eval.h"
#include "src/__support/math/hypot_float_eval.h"
#include "src/__support/math/hypot_integer_eval.h"
#include "src/math/hypot.h"

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#define TOLERANCE 1
#else
#define TOLERANCE 0
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS

#if LIBC_HAS_CONSTANT_EVALUATION
static_assert(LIBC_NAMESPACE::math::integer_eval::hypot(3.0, 4.0) == 5.0);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<double>(
        LIBC_NAMESPACE::math::integer_eval::hypot(
            LIBC_NAMESPACE::fputil::FPBits<double>(uint64_t(3)).get_val(),
            LIBC_NAMESPACE::fputil::FPBits<double>(uint64_t(4)).get_val()))
        .uintval() == uint64_t(5));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypot(
                  0x0.aaf2565475e40p-1022, 0x0.3b8ad4382cc59p-1022) ==
              0x0.b504f9af79459p-1022);
static_assert(LIBC_NAMESPACE::math::integer_eval::hypot(0x1.6a09e667f3b9cp+0,
                                                        0x1.6a09e667f3bcfp+0) ==
              0x1.fffffffffffdfp+0);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<double>(
        LIBC_NAMESPACE::math::integer_eval::hypot(
            LIBC_NAMESPACE::fputil::FPBits<double>(uint64_t(1)).get_val(),
            LIBC_NAMESPACE::fputil::FPBits<double>(uint64_t(1)).get_val()))
        .uintval() == uint64_t(1));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypot(
                  0x0.fffffffffffffp-1022, 0x0.fffffffffffffp-1022) ==
              0x1.6a09e667f3bcbp-1022);
static_assert(LIBC_NAMESPACE::math::integer_eval::hypot(0x1.fffffffffffffp+1023,
                                                        1.0) ==
              0x1.fffffffffffffp+1023);
static_assert(LIBC_NAMESPACE::math::integer_eval::hypot(
                  0x1.6a132af1af105p+1023, 0x1.6a00a1a17af7ep+1023) ==
              0x1.fffffffffffffp+1023);
#endif // LIBC_HAS_CONSTANT_EVALUATION

LIBC_NOINLINE double hypot_double_eval(double x, double y) {
  return LIBC_NAMESPACE::math::double_eval::hypot(x, y);
}

LIBC_NOINLINE double hypot_float_eval(double x, double y) {
  return LIBC_NAMESPACE::math::float_eval::hypot(x, y);
}

LIBC_NOINLINE double hypot_integer_eval(double x, double y) {
  return LIBC_NAMESPACE::math::integer_eval::hypot(x, y);
}

LIBC_NOINLINE double hypot_fputil(double x, double y) {
  return LIBC_NAMESPACE::fputil::hypot<double>(x, y);
}

class HypotSmokeTest : public HypotTestTemplate<double> {
public:
  void test_edge_cases(Func func, int tolerance = 0) {
    if (tolerance != 0)
      return;

    // Test denormal inputs.
    EXPECT_FP_EQ(0x0.c0bf7399534e3p-1022,
                 func(0x0.2c2671b3c16b3p-1022, 0x0.bb9f8fecba9adp-1022));
    EXPECT_FP_EQ(0x1.6a09e667f3bcbp-1022,
                 func(0x0.fffffffffffffp-1022, 0x0.fffffffffffffp-1022));
    EXPECT_FP_EQ(0x0.bffffb1b06483p-1022,
                 func(0x0.603e52daf0bfdp-1022, -0x0.a622d0a9a433bp-1022));

    // Subnormal inputs whose exact hypot is just below min_normal (2^-1022):
    // - b_lo = 70'000'000 * 2^-1074: rounds to min_normal in subnormal 52-bit
    //   FE_TONEAREST, but stays < min_normal in 53-bit unbounded rounding, so
    //   FE_UNDERFLOW is raised in BOTH boundary modes.
    // - b_hi = 90'000'000 * 2^-1074: reaches min_normal in 53-bit unbounded
    //   FE_TONEAREST, so FE_UNDERFLOW is raised ONLY in BEFORE_ROUNDING mode.
    const double b_lo =
        LIBC_NAMESPACE::fputil::FPBits<double>(uint64_t(70'000'000)).get_val();
    const double b_hi =
        LIBC_NAMESPACE::fputil::FPBits<double>(uint64_t(90'000'000)).get_val();

#ifndef LIBC_MATH_HAS_NO_EXCEPT
    constexpr int IEEE_EXCEPT =
        FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;
#endif // !LIBC_MATH_HAS_NO_EXCEPT

    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    EXPECT_FP_EQ(min_normal, func(max_denormal, b_lo));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                FE_UNDERFLOW | FE_INEXACT);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    EXPECT_FP_EQ(min_normal, func(max_denormal, b_hi));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                             ? FE_INEXACT
                             : (FE_UNDERFLOW | FE_INEXACT);
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), expected_exc);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    // Under FE_UPWARD, exact hypot(max_denormal, 0x0.0000005a82799p-1022) is
    // strictly below min_normal even though intermediate r_hi rounds above 1.0
    // (0x1.0000000000001p+0). One ULP higher (0x0.0000005a8279ap-1022) exceeds
    // min_normal and never underflows.
    {
      LIBC_NAMESPACE::fputil::testing::ForceRoundingMode rounding(
          LIBC_NAMESPACE::fputil::testing::RoundingMode::Upward);
      if (rounding.success) {
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        EXPECT_FP_EQ(min_normal, func(max_denormal, 0x0.0000005a82799p-1022));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                                 ? FE_INEXACT
                                 : (FE_UNDERFLOW | FE_INEXACT);
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    expected_exc);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        EXPECT_FP_EQ(min_normal, func(max_denormal, b_lo));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                                 ? FE_INEXACT
                                 : (FE_UNDERFLOW | FE_INEXACT);
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    expected_exc);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        EXPECT_FP_EQ(0x1.0000000000001p-1022,
                     func(max_denormal, 0x0.0000005a8279ap-1022));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    FE_INEXACT);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
      }
    }
    {
      LIBC_NAMESPACE::fputil::testing::ForceRoundingMode rounding(
          LIBC_NAMESPACE::fputil::testing::RoundingMode::Downward);
      if (rounding.success) {
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        EXPECT_FP_EQ(max_denormal, func(max_denormal, b_hi));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    FE_UNDERFLOW | FE_INEXACT);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
      }
    }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

    // Inputs near sqrt(2) sharing top 21 mantissa bits with |x| < |y| (must
    // maintain FastTwoSum ordering and symmetry).
    constexpr double X_S2 = 0x1.6a09e667f3b9cp+0;
    constexpr double Y_S2 = 0x1.6a09e667f3bcfp+0;
    EXPECT_FP_EQ_ROUNDING_NEAREST(0x1.fffffffffffdfp+0, func(X_S2, Y_S2));
    EXPECT_FP_EQ_ROUNDING_NEAREST(0x1.fffffffffffdfp+0, func(Y_S2, X_S2));
    EXPECT_FP_EQ_ROUNDING_UPWARD(0x1.fffffffffffe0p+0, func(X_S2, Y_S2));
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(0x1.fffffffffffdfp+0, func(X_S2, Y_S2));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(0x1.fffffffffffdfp+0, func(X_S2, Y_S2));

    // Large exponent gap with e_a >= 424 and e_b <= -400 (or 0.0) must not
    // raise spurious FE_OVERFLOW during pre-scaling.
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(0x1.0p+450, func(0x1.0p+450, 0.0),
                                             0);
    {
      LIBC_NAMESPACE::fputil::clear_except(static_cast<int>(FE_ALL_EXCEPT));
      EXPECT_FP_EQ_ROUNDING_NEAREST(0x1.0p+450, func(0x1.0p+450, 0x1.0p-450));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_OVERFLOW), 0);
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    }

    // Inputs near the overflow boundary whose exact hypot < DBL_MAX + ulp/2
    // must not spuriously overflow in RN/RD/RZ, while overflowing in RU.
    constexpr double X_OVF = 0x1.6a132af1af105p+1023;
    constexpr double Y_OVF = 0x1.6a00a1a17af7ep+1023;
    {
      LIBC_NAMESPACE::fputil::clear_except(static_cast<int>(FE_ALL_EXCEPT));
      EXPECT_FP_EQ_ROUNDING_NEAREST(0x1.fffffffffffffp+1023,
                                    func(X_OVF, Y_OVF));
      EXPECT_MATH_ERRNO(0);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_OVERFLOW), 0);
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    }
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(0x1.fffffffffffffp+1023, func(X_OVF, Y_OVF));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(0x1.fffffffffffffp+1023,
                                      func(X_OVF, Y_OVF));
    EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(inf, func(X_OVF, Y_OVF),
                                                FE_OVERFLOW | FE_INEXACT);

    // Overflow on both the scaled fast path and the large-gap shortcut must
    // set errno = ERANGE and raise FE_OVERFLOW | FE_INEXACT.
    EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(max_normal, max_normal),
                                FE_OVERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);
    EXPECT_FP_EQ(max_normal, func(max_normal, 1.0));
    EXPECT_MATH_ERRNO(0);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    {
      LIBC_NAMESPACE::fputil::testing::ForceRoundingMode rounding(
          LIBC_NAMESPACE::fputil::testing::RoundingMode::Upward);
      if (rounding.success) {
        EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(X_OVF, Y_OVF),
                                    FE_OVERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
        EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(max_normal, 1.0),
                                    FE_OVERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
      }
    }
    {
      LIBC_NAMESPACE::fputil::testing::ForceRoundingMode rounding(
          LIBC_NAMESPACE::fputil::testing::RoundingMode::Downward);
      if (rounding.success) {
        EXPECT_FP_EQ_WITH_EXCEPTION(max_normal, func(max_normal, max_normal),
                                    FE_OVERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
        EXPECT_FP_EQ(max_normal, func(X_OVF, Y_OVF));
        EXPECT_MATH_ERRNO(0);
      }
    }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

    // Inputs with maximal directed-rounding error near Ziv's margin in RU.
    EXPECT_FP_EQ_ROUNDING_UPWARD(
        0x1.6d80ab722e34bp+0,
        func(0x1.6d80ab722e34ap+0, 0x1.6d80ab722e34ap-26));
    EXPECT_FP_EQ_ROUNDING_UPWARD(
        0x1.7b238bb6930c5p+0,
        func(0x1.7b238bb6930c4p+0, 0x1.7b238bb6930c4p-26));

    // Exact subnormal Pythagorean triple near 2^-1022 / sqrt(2) must not raise
    // spurious FE_UNDERFLOW in any rounding mode.
    constexpr double X_SUB_PYT = 0x0.aaf2565475e40p-1022;
    constexpr double Y_SUB_PYT = 0x0.3b8ad4382cc59p-1022;
    constexpr double Z_SUB_PYT = 0x0.b504f9af79459p-1022;
    {
      LIBC_NAMESPACE::fputil::clear_except(static_cast<int>(FE_ALL_EXCEPT));
      EXPECT_FP_EQ_ALL_ROUNDING(Z_SUB_PYT, func(X_SUB_PYT, Y_SUB_PYT));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_UNDERFLOW), 0);
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    }
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz_daz_normal(Func func) {
    const unsigned modes[] = {
        LIBC_NAMESPACE::testing::FTZ, LIBC_NAMESPACE::testing::DAZ,
        LIBC_NAMESPACE::testing::FTZ | LIBC_NAMESPACE::testing::DAZ};
    for (unsigned mode : modes) {
      LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(mode);
      EXPECT_FP_EQ(0x1.6a09e667f3bcdp-1022, func(0x1.0p-1022, 0x1.0p-1022));
      EXPECT_FP_EQ(0x1.6a09e667f3bf9p-1007,
                   func(0x1.0p-1007, 0x1.000000000003fp-1007));
      EXPECT_FP_EQ(0x1.6a09e667f3bcdp-400, func(0x1.0p-400, 0x1.0p-400));
      EXPECT_FP_EQ(0x1.fffffffffffdfp-1022,
                   func(0x1.6a09e667f3b9cp-1022, 0x1.6a09e667f3bcfp-1022));
    }
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#define LIST_HYPOT_SMOKE_TESTS(suffix, func, tolerance)                        \
  using LlvmLibcHypotTest##suffix = HypotSmokeTest;                            \
  TEST_F(LlvmLibcHypotTest##suffix, SpecialNumbers) {                          \
    test_special_numbers(&func);                                               \
    test_edge_cases(&func, tolerance);                                         \
  }

LIST_HYPOT_SMOKE_TESTS(Default, LIBC_NAMESPACE::hypot, TOLERANCE)
LIST_HYPOT_SMOKE_TESTS(DoubleEval, hypot_double_eval, TOLERANCE)
LIST_HYPOT_SMOKE_TESTS(FloatEval, hypot_float_eval, /*tolerance=*/0)
LIST_HYPOT_SMOKE_TESTS(IntegerEval, hypot_integer_eval, /*tolerance=*/0)
LIST_HYPOT_SMOKE_TESTS(FPUtil, hypot_fputil, /*tolerance=*/0)

#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcHypotTestDefault, FTZDAZNormal) {
  test_ftz_daz_normal(&LIBC_NAMESPACE::hypot);
}
TEST_F(LlvmLibcHypotTestDoubleEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypot_double_eval);
}
TEST_F(LlvmLibcHypotTestFloatEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypot_float_eval);
}
TEST_F(LlvmLibcHypotTestIntegerEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypot_integer_eval);
}
#endif // LIBC_TEST_FTZ_DAZ
