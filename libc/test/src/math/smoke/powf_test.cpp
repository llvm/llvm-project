//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke tests for powf.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/math/powf_double_eval.h"
#include "src/__support/math/powf_float_eval.h"
#include "src/math/powf.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#define TOLERANCE 1
#else
#define TOLERANCE 0
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS

#if defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) ||                               \
    defined(LIBC_MATH_HAS_FLOAT_ONLY)
#define DEFAULT_TOLERANCE 1
#else
#define DEFAULT_TOLERANCE 0
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS || LIBC_MATH_HAS_FLOAT_ONLY

using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
using LIBC_NAMESPACE::fputil::testing::RoundingMode;

class PowfTest : public LIBC_NAMESPACE::testing::FPTest<float> {
public:
  void test_special_numbers(float (*func)(float, float), int tolerance = 0) {
    constexpr float neg_odd_integer = -3.0f;
    constexpr float neg_even_integer = -6.0f;
    constexpr float neg_non_integer = -1.1f;
    constexpr float pos_odd_integer = 5.0f;
    constexpr float pos_even_integer = 8.0f;
    constexpr float pos_non_integer = 1.3f;
    constexpr float one_half = 0.5f;

    for (int i = 0; i < N_ROUNDING_MODES; ++i) {
      ForceRoundingMode __r(ROUNDING_MODES[i]);
      if (!__r.success)
        continue;

      // pow( sNaN, exponent)
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, sNaN), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, neg_odd_integer),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, neg_even_integer),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, pos_odd_integer),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, pos_even_integer),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, one_half), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, zero), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, neg_zero), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, inf), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, neg_inf), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(sNaN, aNaN), FE_INVALID);

      // pow( 0.0f, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(zero, sNaN), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(zero, neg_odd_integer),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(zero, neg_even_integer),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(zero, neg_non_integer),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(zero, -0x1.0p40f), FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ(zero, func(zero, pos_odd_integer));
      EXPECT_FP_EQ(zero, func(zero, pos_even_integer));
      EXPECT_FP_EQ(zero, func(zero, pos_non_integer));
      EXPECT_FP_EQ(zero, func(zero, one_half));
      EXPECT_FP_EQ(1.0f, func(zero, zero));
      EXPECT_FP_EQ(1.0f, func(zero, neg_zero));
      EXPECT_FP_EQ(0.0f, func(zero, inf));
      EXPECT_FP_EQ(inf, func(zero, neg_inf));
      EXPECT_FP_IS_NAN(func(zero, aNaN));

      // pow( -0.0f, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_zero, sNaN), FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(neg_inf, func(neg_zero, neg_odd_integer),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(neg_zero, neg_even_integer),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(neg_zero, neg_non_integer),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(neg_zero, -0x1.0p40f),
                                  FE_DIVBYZERO);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ(neg_zero, func(neg_zero, pos_odd_integer));
      EXPECT_FP_EQ(zero, func(neg_zero, pos_even_integer));
      EXPECT_FP_EQ(zero, func(neg_zero, pos_non_integer));
      EXPECT_FP_EQ(zero, func(neg_zero, one_half));
      EXPECT_FP_EQ(1.0f, func(neg_zero, zero));
      EXPECT_FP_EQ(1.0f, func(neg_zero, neg_zero));
      EXPECT_FP_EQ(0.0f, func(neg_zero, inf));
      EXPECT_FP_EQ(inf, func(neg_zero, neg_inf));
      EXPECT_FP_IS_NAN(func(neg_zero, aNaN));

      // pow( 1.0f, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(1.0f, sNaN), FE_INVALID);
      EXPECT_FP_EQ(1.0f, func(1.0f, neg_odd_integer));
      EXPECT_FP_EQ(1.0f, func(1.0f, neg_even_integer));
      EXPECT_FP_EQ(1.0f, func(1.0f, neg_non_integer));
      EXPECT_FP_EQ(1.0f, func(1.0f, pos_odd_integer));
      EXPECT_FP_EQ(1.0f, func(1.0f, pos_even_integer));
      EXPECT_FP_EQ(1.0f, func(1.0f, pos_non_integer));
      EXPECT_FP_EQ(1.0f, func(1.0f, one_half));
      EXPECT_FP_EQ(1.0f, func(1.0f, zero));
      EXPECT_FP_EQ(1.0f, func(1.0f, neg_zero));
      EXPECT_FP_EQ(1.0f, func(1.0f, inf));
      EXPECT_FP_EQ(1.0f, func(1.0f, neg_inf));
      EXPECT_FP_EQ(1.0f, func(1.0f, aNaN));

      // pow( -1.0f, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(-1.0f, sNaN), FE_INVALID);
      EXPECT_FP_EQ(-1.0f, func(-1.0f, neg_odd_integer));
      EXPECT_FP_EQ(1.0f, func(-1.0f, neg_even_integer));
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(-1.0f, neg_non_integer),
                                  FE_INVALID);
      EXPECT_FP_EQ(-1.0f, func(-1.0f, pos_odd_integer));
      EXPECT_FP_EQ(1.0f, func(-1.0f, pos_even_integer));
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(-1.0f, pos_non_integer),
                                  FE_INVALID);
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(-1.0f, one_half), FE_INVALID);
      EXPECT_FP_EQ(1.0f, func(-1.0f, zero));
      EXPECT_FP_EQ(1.0f, func(-1.0f, neg_zero));
      EXPECT_FP_EQ(1.0f, func(-1.0f, inf));
      EXPECT_FP_EQ(1.0f, func(-1.0f, neg_inf));
      EXPECT_FP_IS_NAN(func(-1.0f, aNaN));

      // pow( inf, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(inf, sNaN), FE_INVALID);
      EXPECT_FP_EQ(0.0f, func(inf, neg_odd_integer));
      EXPECT_FP_EQ(0.0f, func(inf, neg_even_integer));
      EXPECT_FP_EQ(0.0f, func(inf, neg_non_integer));
      EXPECT_FP_EQ(inf, func(inf, pos_odd_integer));
      EXPECT_FP_EQ(inf, func(inf, pos_even_integer));
      EXPECT_FP_EQ(inf, func(inf, pos_non_integer));
      EXPECT_FP_EQ(inf, func(inf, one_half));
      EXPECT_FP_EQ(1.0f, func(inf, zero));
      EXPECT_FP_EQ(1.0f, func(inf, neg_zero));
      EXPECT_FP_EQ(inf, func(inf, inf));
      EXPECT_FP_EQ(0.0f, func(inf, neg_inf));
      EXPECT_FP_IS_NAN(func(inf, aNaN));

      // pow( -inf, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(neg_inf, sNaN), FE_INVALID);
      EXPECT_FP_EQ(-0.0f, func(neg_inf, neg_odd_integer));
      EXPECT_FP_EQ(0.0f, func(neg_inf, neg_even_integer));
      EXPECT_FP_EQ(0.0f, func(neg_inf, neg_non_integer));
      EXPECT_FP_EQ(neg_inf, func(neg_inf, pos_odd_integer));
      EXPECT_FP_EQ(inf, func(neg_inf, pos_even_integer));
      EXPECT_FP_EQ(inf, func(neg_inf, pos_non_integer));
      EXPECT_FP_EQ(inf, func(neg_inf, one_half));
      EXPECT_FP_EQ(1.0f, func(neg_inf, zero));
      EXPECT_FP_EQ(1.0f, func(neg_inf, neg_zero));
      EXPECT_FP_EQ(inf, func(neg_inf, inf));
      EXPECT_FP_EQ(0.0f, func(neg_inf, neg_inf));
      EXPECT_FP_IS_NAN(func(neg_inf, aNaN));

      // pow( aNaN, exponent )
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(aNaN, sNaN), FE_INVALID);
      EXPECT_FP_IS_NAN(func(aNaN, neg_odd_integer));
      EXPECT_FP_IS_NAN(func(aNaN, neg_even_integer));
      EXPECT_FP_IS_NAN(func(aNaN, neg_non_integer));
      EXPECT_FP_IS_NAN(func(aNaN, pos_odd_integer));
      EXPECT_FP_IS_NAN(func(aNaN, pos_even_integer));
      EXPECT_FP_IS_NAN(func(aNaN, pos_non_integer));
      EXPECT_FP_IS_NAN(func(aNaN, one_half));
      EXPECT_FP_EQ(1.0f, func(aNaN, zero));
      EXPECT_FP_EQ(1.0f, func(aNaN, neg_zero));
      EXPECT_FP_IS_NAN(func(aNaN, inf));
      EXPECT_FP_IS_NAN(func(aNaN, neg_inf));
      EXPECT_FP_IS_NAN(func(aNaN, aNaN));

      // Exact powers of 2:
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(2.0f, sNaN), FE_INVALID);
      EXPECT_FP_EQ(0x1.0p15f, func(2.0f, 15.0f));
      EXPECT_FP_EQ(0x1.0p126f, func(2.0f, 126.0f));
      EXPECT_FP_EQ(0x1.0p-45f, func(2.0f, -45.0f));
      EXPECT_FP_EQ(0x1.0p-126f, func(2.0f, -126.0f));
      EXPECT_FP_EQ(0x1.0p-149f, func(2.0f, -149.0f));

      // Powers of 10:
      EXPECT_FP_EQ(1.0f, func(10.0f, 0.0f));
      if (tolerance == 0) {
        EXPECT_FP_EQ(10.0f, func(10.0f, 1.0f));
        EXPECT_FP_EQ(100.0f, func(10.0f, 2.0f));
        EXPECT_FP_EQ(1000.0f, func(10.0f, 3.0f));
        EXPECT_FP_EQ(10000.0f, func(10.0f, 4.0f));
        EXPECT_FP_EQ(100000.0f, func(10.0f, 5.0f));
        EXPECT_FP_EQ(1000000.0f, func(10.0f, 6.0f));
        EXPECT_FP_EQ(10000000.0f, func(10.0f, 7.0f));
        EXPECT_FP_EQ(100000000.0f, func(10.0f, 8.0f));
        EXPECT_FP_EQ(1000000000.0f, func(10.0f, 9.0f));
        EXPECT_FP_EQ(10000000000.0f, func(10.0f, 10.0f));
      } else {
        auto check_close = [tolerance](float act, float exp) {
          uint32_t a = FPBits(act).uintval();
          uint32_t e = FPBits(exp).uintval();
          EXPECT_LE(a >= e ? a - e : e - a, static_cast<uint32_t>(tolerance));
        };
        check_close(func(10.0f, 1.0f), 10.0f);
        check_close(func(10.0f, 2.0f), 100.0f);
        check_close(func(10.0f, 3.0f), 1000.0f);
        check_close(func(10.0f, 4.0f), 10000.0f);
        check_close(func(10.0f, 5.0f), 100000.0f);
        check_close(func(10.0f, 6.0f), 1000000.0f);
        check_close(func(10.0f, 7.0f), 10000000.0f);
        check_close(func(10.0f, 8.0f), 100000000.0f);
        check_close(func(10.0f, 9.0f), 1000000000.0f);
        check_close(func(10.0f, 10.0f), 10000000000.0f);
      }
      EXPECT_FP_EQ_WITH_EXCEPTION(aNaN, func(10.0f, sNaN), FE_INVALID);

      // Overflow / Underflow:
      float expected_pos_ovf = (ROUNDING_MODES[i] == RoundingMode::Downward ||
                                ROUNDING_MODES[i] == RoundingMode::TowardZero)
                                   ? max_normal
                                   : inf;
      float expected_pos_udf =
          (ROUNDING_MODES[i] == RoundingMode::Upward) ? min_denormal : zero;
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(3.1f, 201.0f),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf, func(3.1f, -201.0f),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      // k == 128 boundary overflow (81 * log2(3) ~ 128.38):
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(3.0f, 81.0f),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      // Special-input y == 2.0f overflow and underflow:
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(max_normal, 2.0f),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_ovf, func(0x1.0p64f, 2.0f),
                                  FE_OVERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf, func(min_normal, 2.0f),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);
      EXPECT_FP_EQ_WITH_EXCEPTION(expected_pos_udf, func(0x1.0p-76f, 2.0f),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_MATH_ERRNO(ERANGE);

      if (tolerance == 0) {
        // Exact subnormal square: no underflow or ERANGE.
        libc_errno = 0;
        EXPECT_FP_EQ_WITH_EXCEPTION(0x1.0p-128f, func(0x1.0p-64f, 2.0f), 0);
        EXPECT_MATH_ERRNO(0);
        // Inexact subnormal square: signals underflow and ERANGE.
        // (2^-64 + 2^-87)^2 = 2^-128 + 2^-150 + 2^-174 (> halfway).
        float expected_sq_sub = (ROUNDING_MODES[i] == RoundingMode::Nearest ||
                                 ROUNDING_MODES[i] == RoundingMode::Upward)
                                    ? 0x0.400002p-126f
                                    : 0x0.400000p-126f;
        EXPECT_FP_EQ_WITH_EXCEPTION(expected_sq_sub,
                                    func(0x1.000002p-64f, 2.0f),
                                    FE_UNDERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);

        // Underflow boundary at +-min_normal: exact values are in
        // (2^-126 * (1 - 2^-25), 2^-126) and its negation, which round to
        // +-min_normal in FE_TONEAREST (underflow only in BEFORE_ROUNDING).
        if (ROUNDING_MODES[i] == RoundingMode::Nearest) {
#ifndef LIBC_MATH_HAS_NO_EXCEPT
          constexpr int IEEE_EXCEPT = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW |
                                      FE_UNDERFLOW | FE_INEXACT;
          int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                                 ? FE_INEXACT
                                 : (FE_UNDERFLOW | FE_INEXACT);
#endif // !LIBC_MATH_HAS_NO_EXCEPT
          libc_errno = 0;
          LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
          EXPECT_FP_EQ(min_normal, func(0x1.0a4p+0f, -0x1.16155p+11f));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
          if (math_errhandling & MATH_ERREXCEPT) {
            EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                      expected_exc);
          }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
          EXPECT_MATH_ERRNO(
              LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING ? 0 : ERANGE);

          libc_errno = 0;
          LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
          EXPECT_FP_EQ(-min_normal, func(-0x1.1479fep+0f, -1135.0f));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
          if (math_errhandling & MATH_ERREXCEPT) {
            EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                      expected_exc);
          }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
          EXPECT_MATH_ERRNO(
              LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING ? 0 : ERANGE);
        }
      }

      // Hard-to-round and Ziv boundary regression cases:
      if (tolerance == 0) {
        struct BoundaryCase {
          float x, y, rn, ru, rd, rz;
        };
        constexpr BoundaryCase CASES[] = {
            {-0x1.00001ap+0f, 0x1.74e656p+23f, -0x1.3f6b5p+27f,
             -0x1.3f6b4ep+27f, -0x1.3f6b5p+27f, -0x1.3f6b4ep+27f},
            {0x1.07ff94p+0f, 0x1.66f632p+11f, 0x1.603f72p+127f,
             0x1.603f74p+127f, 0x1.603f72p+127f, 0x1.603f72p+127f},
            {0x1.07ffc4p+0f, 0x1.654c2p+11f, 0x1.d76f3ap+126f, 0x1.d76f3ap+126f,
             0x1.d76f38p+126f, 0x1.d76f38p+126f},
            {0x1.07ffdap+0f, 0x1.088644p-1f, 0x1.041a28p+0f, 0x1.041a28p+0f,
             0x1.041a26p+0f, 0x1.041a26p+0f},
            // Ziv bound, normal outputs, directed rounding modes:
            {0x1.033f5p+0f, 0x1.6046d6p+12f, 0x1.69f9bcp+102f, 0x1.69f9bep+102f,
             0x1.69f9bcp+102f, 0x1.69f9bcp+102f},
            {0x1.fc82cp-1f, -0x1.21d544p+13f, 0x1.69f5f2p+91f, 0x1.69f5f4p+91f,
             0x1.69f5f2p+91f, 0x1.69f5f2p+91f},
            // Ziv bound, denormal outputs, with FMA:
            {0x1.076d1p+0f, -0x1.7f6684p+11f, 0x1.6172ap-127f, 0x1.6172ap-127f,
             0x1.61729cp-127f, 0x1.61729cp-127f},
            {0x1.034e48p+0f, -0x1.ab44fep+12f, 0x1.5f2004p-127f,
             0x1.5f2008p-127f, 0x1.5f2004p-127f, 0x1.5f2004p-127f},
            // Ziv bound, denormal outputs, without FMA:
            {0x1.03a794p+0f, -0x1.829d22p+12f, 0x1.6a0d7p-127f, 0x1.6a0d7p-127f,
             0x1.6a0d6cp-127f, 0x1.6a0d6cp-127f},
            {0x1.038072p+0f, -0x1.968f44p+12f, 0x1.6a1d6p-128f,
             0x1.6a1d68p-128f, 0x1.6a1d6p-128f, 0x1.6a1d6p-128f},
            // Exact results and an exact midpoint (62.5 * 2^-149):
            {3.0f, 3.0f, 27.0f, 27.0f, 27.0f, 27.0f},
            {9.0f, 2.5f, 243.0f, 243.0f, 243.0f, 243.0f},
            {0x1.4p-48f, 3.0f, 0x1.fp-144f, 0x1.f8p-144f, 0x1.fp-144f,
             0x1.fp-144f},
        };
        for (const auto &c : CASES) {
          volatile float vx = c.x;
          volatile float vy = c.y;
          float expected = c.rn;
          if (ROUNDING_MODES[i] == RoundingMode::Upward)
            expected = c.ru;
          else if (ROUNDING_MODES[i] == RoundingMode::Downward)
            expected = c.rd;
          else if (ROUNDING_MODES[i] == RoundingMode::TowardZero)
            expected = c.rz;
          EXPECT_FP_EQ(expected, func(vx, vy));
        }
      }
    }

    EXPECT_FP_EQ(-0.0f, func(-0.015625f, 25.0f));
    EXPECT_FP_EQ(0.0f, func(-0.015625f, 26.0f));
  }

  void test_subnormal_base(float (*func)(float, float), int tolerance = 0) {
    if (tolerance == 0) {
      EXPECT_FP_EQ(0x1.0p-32f, func(0x1.0p-128f, 0.25f));
      EXPECT_FP_EQ(0x1.0p96f, func(0x1.0p-128f, -0.75f));
      EXPECT_FP_EQ(0x1.90a962p-33f, func(0x1.8p-130f, 0.25f));
      EXPECT_FP_EQ(0x1.47238cp+32f, func(0x1.8p-130f, -0.25f));
    } else {
      auto check_close = [tolerance](float act, float exp) {
        uint32_t a = FPBits(act).uintval();
        uint32_t e = FPBits(exp).uintval();
        EXPECT_LE(a >= e ? a - e : e - a, static_cast<uint32_t>(tolerance));
      };
      check_close(func(0x1.0p-128f, 0.25f), 0x1.0p-32f);
      check_close(func(0x1.0p-128f, -0.75f), 0x1.0p96f);
      check_close(func(0x1.8p-130f, 0.25f), 0x1.90a962p-33f);
      check_close(func(0x1.8p-130f, -0.25f), 0x1.47238cp+32f);
    }
  }

  void test_range_underflow(float (*func)(float, float)) {
    constexpr float BASES[] = {0x1.8p-2f, 0x1.fffffep-2f, 0x1.8p-130f};
    constexpr float EXPONENTS[] = {150.0f, 150.0f, 1.25f};
    for (int mode = 0; mode < N_ROUNDING_MODES; ++mode) {
      ForceRoundingMode rounding(ROUNDING_MODES[mode]);
      if (!rounding.success)
        continue;
      float positive =
          ROUNDING_MODES[mode] == RoundingMode::Upward ? min_denormal : zero;
      float negative = ROUNDING_MODES[mode] == RoundingMode::Downward
                           ? -min_denormal
                           : neg_zero;
      for (unsigned index = 0; index < 3; ++index)
        EXPECT_FP_EQ_WITH_EXCEPTION(positive,
                                    func(BASES[index], EXPONENTS[index]),
                                    FE_UNDERFLOW | FE_INEXACT);
      EXPECT_FP_EQ_WITH_EXCEPTION(negative, func(-0x1.8p-2f, 151.0f),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_FP_EQ_WITH_EXCEPTION(negative, func(-0x1.8p-130f, 3.0f),
                                  FE_UNDERFLOW | FE_INEXACT);

      constexpr float SUBNORMAL_BOUND = 150.0f / 126.0f;
      uint32_t bound_bits = FPBits(SUBNORMAL_BOUND).uintval();
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
      // FIXME: this should work even with skip accurate pass
      float boundary = ROUNDING_MODES[mode] == RoundingMode::Upward ||
                               ROUNDING_MODES[mode] == RoundingMode::Nearest
                           ? min_denormal
                           : zero;
      EXPECT_FP_EQ_WITH_EXCEPTION(boundary, func(0x1.fffffep-2f, 0x1.2bfffep7f),
                                  FE_UNDERFLOW | FE_INEXACT);
      EXPECT_FP_EQ_WITH_EXCEPTION(
          boundary, func(0x1.fffffcp-127f, FPBits(bound_bits - 1).get_val()),
          FE_UNDERFLOW | FE_INEXACT);
#endif // ndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
      EXPECT_FP_EQ_WITH_EXCEPTION(
          positive, func(0x1.fffffcp-127f, FPBits(bound_bits + 1).get_val()),
          FE_UNDERFLOW | FE_INEXACT);
    }
  }

  void test_underflow_boundary([[maybe_unused]] float (*func)(float, float),
                               [[maybe_unused]] int tolerance = 0) {
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
    if (tolerance != 0)
      return;

#ifndef LIBC_MATH_HAS_NO_EXCEPT
    constexpr int IEEE_EXCEPT =
        FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;
#endif // !LIBC_MATH_HAS_NO_EXCEPT

    // Exact (-0x1.cb896ep-2)^109 * 2^126 = -0.9999999696453431..., which lies
    // in (-1, -1 + 2^-24) and above the 24-bit midpoint -1 + 2^-25.
    // - FE_TONEAREST: rounds to -min_normal, but 24-bit unbounded rounding
    //   stays at -0x1.fffffep-1f, so FE_UNDERFLOW and ERANGE are raised in both
    //   boundary modes.
    // - FE_DOWNWARD: rounds to -min_normal and signed 24-bit unbounded rounding
    //   reaches -1.0f, so FE_UNDERFLOW and ERANGE are raised only in
    //   BEFORE_ROUNDING mode.
    constexpr float X = -0x1.cb896ep-2f;
    constexpr float Y = 109.0f;

    {
      ForceRoundingMode rounding(RoundingMode::Nearest);
      if (rounding.success) {
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        EXPECT_FP_EQ(-min_normal, func(X, Y));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    FE_UNDERFLOW | FE_INEXACT);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        EXPECT_MATH_ERRNO(ERANGE);
      }
    }

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    {
      ForceRoundingMode rounding(RoundingMode::Downward);
      if (rounding.success) {
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        EXPECT_FP_EQ(-min_normal, func(X, Y));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                                 ? FE_INEXACT
                                 : (FE_UNDERFLOW | FE_INEXACT);
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    expected_exc);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        EXPECT_MATH_ERRNO(
            LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING ? 0 : ERANGE);
      }
    }

    constexpr RoundingMode SUBNORMAL_MODES[2] = {RoundingMode::Upward,
                                                 RoundingMode::TowardZero};
    for (RoundingMode mode : SUBNORMAL_MODES) {
      ForceRoundingMode rounding(mode);
      if (!rounding.success)
        continue;
      libc_errno = 0;
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(-max_denormal, func(X, Y));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      if (math_errhandling & MATH_ERREXCEPT) {
        EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                  FE_UNDERFLOW | FE_INEXACT);
      }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
      EXPECT_MATH_ERRNO(ERANGE);
    }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#endif // !LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz(float (*func)(float, float)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);
    volatile float x = -min_denormal;
    volatile float y = 0.5f;
    float funcRes = func(x, y);
    EXPECT_FP_IS_NAN(funcRes);
    volatile float two = 2.0f;
    volatile float d = min_denormal;
    EXPECT_FP_EQ(1.0f, func(two, d));
  }

  void test_daz(float (*func)(float, float)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);
    volatile float x = -min_denormal;
    volatile float y = 0.5f;
    EXPECT_FP_EQ(0.0f, func(x, y));
    volatile float two = 2.0f;
    volatile float d = min_denormal;
    EXPECT_FP_EQ(1.0f, func(two, d));
  }

  void test_ftzdaz(float (*func)(float, float)) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |
                                               LIBC_NAMESPACE::testing::DAZ);
    volatile float x = -min_denormal;
    volatile float y = 0.5f;
    EXPECT_FP_EQ(0.0f, func(x, y));
    volatile float two = 2.0f;
    volatile float d = min_denormal;
    EXPECT_FP_EQ(1.0f, func(two, d));
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#ifdef LIBC_TEST_FTZ_DAZ
#define LIST_POWF_FTZ_DAZ_TESTS(suffix, func)                                  \
  TEST_F(LlvmLibcPowfTest##suffix, FTZMode) { test_ftz(&func); }               \
  TEST_F(LlvmLibcPowfTest##suffix, DAZMode) { test_daz(&func); }               \
  TEST_F(LlvmLibcPowfTest##suffix, FTZDAZMode) { test_ftzdaz(&func); }
#else
#define LIST_POWF_FTZ_DAZ_TESTS(suffix, func)
#endif // LIBC_TEST_FTZ_DAZ

#define LIST_POWF_TESTS(suffix, func, tolerance)                               \
  using LlvmLibcPowfTest##suffix = PowfTest;                                   \
  TEST_F(LlvmLibcPowfTest##suffix, SpecialNumbers) {                           \
    test_special_numbers(&func, tolerance);                                    \
  }                                                                            \
  TEST_F(LlvmLibcPowfTest##suffix, SubnormalBase) {                            \
    test_subnormal_base(&func, tolerance);                                     \
  }                                                                            \
  TEST_F(LlvmLibcPowfTest##suffix, RangeUnderflow) {                           \
    test_range_underflow(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcPowfTest##suffix, UnderflowBoundary) {                        \
    test_underflow_boundary(&func, tolerance);                                 \
  }                                                                            \
  LIST_POWF_FTZ_DAZ_TESTS(suffix, func)                                        \
  static_assert(true, "Require semicolon.")

LIST_POWF_TESTS(Default, LIBC_NAMESPACE::powf, DEFAULT_TOLERANCE);
LIST_POWF_TESTS(DoubleEval, LIBC_NAMESPACE::math::double_eval::powf, TOLERANCE);
LIST_POWF_TESTS(FloatEval, LIBC_NAMESPACE::math::float_eval::powf,
                /*tolerance=*/1);
