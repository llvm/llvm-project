//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for atan.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/atan_double_eval.h"
#include "src/__support/math/atan_double_eval_fast.h"
#include "src/math/atan.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#define TOLERANCE 1
#else
#define TOLERANCE 0
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS

#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#define ALL_ROUNDING_EVAL false
#else
#define ALL_ROUNDING_EVAL true
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

#if defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) ||                               \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#define ALL_ROUNDING false
#else
#define ALL_ROUNDING true
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS ||
       // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;
using LIBC_NAMESPACE::testing::tlog;

LIBC_NOINLINE double atan_double_eval(double x) {
  return LIBC_NAMESPACE::math::double_eval::atan(x);
}

LIBC_NOINLINE double atan_double_eval_fast(double x) {
  return LIBC_NAMESPACE::math::double_eval_fast::atan(x);
}

LIBC_NOINLINE double atan_double_eval_small(double x) {
  return LIBC_NAMESPACE::math::double_eval_small::atan(x);
}

class AtanTest : public LIBC_NAMESPACE::testing::FPTest<double> {
public:
  void test_tricky_inputs(double (*func)(double), double ulp_tolerance,
                          double dir_ulp_tolerance, bool all_rounding) {
    constexpr double INPUTS[] = {
        // Subnormal and small normal inputs:
        0x0.0000000000001p-1022,
        0x0.0000000000003p-1022,
        0x0.fffffffffffffp-1022,
        0x1.0p-1022,
        0x1.0000000000001p-1022,
        0x1.8000000000001p-1021,
        0x1.fe48bdeead11fp-1017,
        0x1.fffffffffffffp-969,
        // Small-argument threshold (|x| - |atan(x)| crosses ulp(x^-) / 2) and
        // fast-path cutoff 2^-27 with immediate neighbors:
        0x1.fffffffffffffp-28,
        0x1.0p-27,
        0x1.0000000000001p-27,
        0x1.d12ed0af1a27fp-27,
        0x1.d12ed0af1a280p-27,
        0x1.fffffffffffffp-27,
        0x1.0p-26,
        // Hardest-to-round worst-case inputs (127-bit and 118-bit):
        0x1.e000000000546p-21,
        0x1.a933fe176b375p-3,
        0x1.6298b5896ed3cp+1,
        // Interval transitions (idx = 0, 1, 2 and reciprocals):
        0x1.0p-7,
        0x1.8p-6,
        0x1.854da396848acp-6,
        0x1.87e81d0c593fcp-6,
        0x1.0p-5,
        0x1.fffffffffffffp-1,
        1.0,
        0x1.0000000000001p+0,
        42.5,
        64.0,
        128.0,
        // Large-argument threshold (|atan(x)| crosses PI_OVER_2.hi) and
        // fast-path cutoff 2^54 with immediate neighbors:
        0x1.0p+53,
        0x1.d02967c31cdb4p+53,
        0x1.d02967c31cdb5p+53,
        0x1.fffffffffffffp+53,
        0x1.0p+54,
        0x1.0000000000001p+54,
        0x1.fffffffffffffp+1023,
    };
    auto check_mode = [&](mpfr::RoundingMode mode, double tol) {
      mpfr::ForceRoundingMode __r(mode);
      if (!__r.success)
        return;
      for (double x : INPUTS) {
        EXPECT_MPFR_MATCH(mpfr::Operation::Atan, x, func(x), tol, mode);
        EXPECT_MPFR_MATCH(mpfr::Operation::Atan, -x, func(-x), tol, mode);
      }
    };
    check_mode(mpfr::RoundingMode::Nearest, ulp_tolerance);
    if (all_rounding) {
      check_mode(mpfr::RoundingMode::Downward, dir_ulp_tolerance);
      check_mode(mpfr::RoundingMode::Upward, dir_ulp_tolerance);
      check_mode(mpfr::RoundingMode::TowardZero, dir_ulp_tolerance);
    }
  }

  void test_in_range(double (*func)(double), double ulp_tolerance,
                     double dir_ulp_tolerance, bool all_rounding) {
    constexpr uint64_t COUNT = 1'231;
    constexpr uint64_t START = FPBits(0x1.0p-60).uintval();
    constexpr uint64_t STOP = FPBits(0x1.0p60).uintval();
    constexpr uint64_t STEP = (STOP - START) / COUNT;

    auto test = [&](mpfr::RoundingMode rounding_mode, double mode_tol) {
      mpfr::ForceRoundingMode __r(rounding_mode);
      if (!__r.success)
        return;

      uint64_t fails = 0;
      uint64_t count = 0;
      uint64_t cc = 0;
      double mx = 0.0, mr = 0.0;
      double tol = mode_tol;

      auto check = [&](double x) {
        libc_errno = 0;
        double result = func(x);
        ++cc;
        ++count;

        if (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(mpfr::Operation::Atan, x, result,
                                               mode_tol, rounding_mode)) {
          ++fails;
          while (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(
              mpfr::Operation::Atan, x, result, tol, rounding_mode)) {
            mx = x;
            mr = result;

            if (tol > 1000.0)
              break;

            tol *= 2.0;
          }
        }
      };

      for (uint64_t i = 0, v = START; i <= COUNT; ++i, v += STEP) {
        if (FPBits(v).is_inf_or_nan())
          continue;
        double x = FPBits(v).get_val();
        check(x);
        check(-x);
      }
      if (fails) {
        tlog << " Atan failed: " << fails << "/" << count << "/" << cc
             << " tests.\n";
        tlog << "   Max ULPs is at most: " << static_cast<uint64_t>(tol)
             << ".\n";
        EXPECT_MPFR_MATCH(mpfr::Operation::Atan, mx, mr, mode_tol,
                          rounding_mode);
      }
    };

    tlog << " Test Rounding To Nearest...\n";
    test(mpfr::RoundingMode::Nearest, ulp_tolerance);

    if (all_rounding) {
      tlog << " Test Rounding Downward...\n";
      test(mpfr::RoundingMode::Downward, dir_ulp_tolerance);

      tlog << " Test Rounding Upward...\n";
      test(mpfr::RoundingMode::Upward, dir_ulp_tolerance);

      tlog << " Test Rounding Toward Zero...\n";
      test(mpfr::RoundingMode::TowardZero, dir_ulp_tolerance);
    }
  }
};

#define LIST_ATAN_TESTS(suffix, func, ulp_tolerance, dir_ulp_tolerance,        \
                        all_rounding)                                          \
  using LlvmLibcAtanTest##suffix = AtanTest;                                   \
  TEST_F(LlvmLibcAtanTest##suffix, TrickyInputs) {                             \
    test_tricky_inputs(&func, ulp_tolerance, dir_ulp_tolerance, all_rounding); \
  }                                                                            \
  TEST_F(LlvmLibcAtanTest##suffix, InDoubleRange) {                            \
    test_in_range(&func, ulp_tolerance, dir_ulp_tolerance, all_rounding);      \
  }                                                                            \
  static_assert(true, "Require semicolon.")

LIST_ATAN_TESTS(Default, LIBC_NAMESPACE::atan,
                /*ulp_tolerance=*/TOLERANCE + 0.5,
                /*dir_ulp_tolerance=*/TOLERANCE + 0.5,
                /*all_rounding=*/ALL_ROUNDING);
LIST_ATAN_TESTS(DoubleEval, atan_double_eval,
                /*ulp_tolerance=*/0.5,
                /*dir_ulp_tolerance=*/0.5,
                /*all_rounding=*/ALL_ROUNDING_EVAL);
LIST_ATAN_TESTS(DoubleEvalFast, atan_double_eval_fast,
                /*ulp_tolerance=*/1.0,
                /*dir_ulp_tolerance=*/2.0,
                /*all_rounding=*/ALL_ROUNDING_EVAL);
LIST_ATAN_TESTS(DoubleEvalSmall, atan_double_eval_small,
                /*ulp_tolerance=*/1.0,
                /*dir_ulp_tolerance=*/2.0,
                /*all_rounding=*/ALL_ROUNDING_EVAL);
