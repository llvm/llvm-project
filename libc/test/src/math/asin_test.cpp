//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for asin.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/asin_double_eval.h"
#include "src/math/asin.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#define ALL_ROUNDING false
#else
#define ALL_ROUNDING true
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;
using LIBC_NAMESPACE::testing::tlog;

LIBC_NOINLINE double asin_double_eval(double x) {
  return LIBC_NAMESPACE::math::double_eval::asin(x);
}

class AsinTest : public LIBC_NAMESPACE::testing::FPTest<double> {
public:
  void test_tricky_inputs(double (*func)(double), double ulp_tolerance,
                          bool all_rounding) {
    constexpr double INPUTS[] = {
        // Subnormal and small normal inputs:
        0x0.0000000000001p-1022,
        0x0.0000000000003p-1022,
        0x0.fffffffffffffp-1022,
        0x1.0p-1022,
        0x1.0000000000001p-1022,
        0x1.fe48bdeead11fp-1017,
        0x1.fffffffffffffp-969,
        // Small-argument threshold (|asin(x)| - |x| crosses ulp(x) / 2):
        0x1.0p-26,
        0x1.7137449123ef5p-26,
        0x1.7137449123ef6p-26,
        0x1.fffffffffffffp-26,
        0x1.0p-25,
        // Hardest-to-round inputs from CORE-MATH asin.wc:
        0x1.dfffffffff02ep-20,
        0x1.e9950730c4696p-2,
        0x1.d5b05a89d3e77p-1,
        // Range transitions, bin boundaries, and exact sqrt(k/64) points:
        0x1.0p-7,
        0x1.0p-4,
        0x1.0p-3,
        0x1.6a09e667f3bcdp-3,
        0x1.0p-2,
        0x1.fffffffffffffp-2,
        0.5,
        0x1.0000000000001p-1,
        0x1.8p-1,
        0x1.c000000000000p-1,
        0x1.f000000000000p-1,
        0x1.ffffffffffdcp-1,
        0x1.fffffffffffffp-1,
        1.0,
    };
    auto check_both_signs = [&](double x) {
      if (all_rounding) {
        EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Asin, x, func(x),
                                       ulp_tolerance);
        EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Asin, -x, func(-x),
                                       ulp_tolerance);
      } else {
        EXPECT_MPFR_MATCH(mpfr::Operation::Asin, x, func(x), ulp_tolerance);
        EXPECT_MPFR_MATCH(mpfr::Operation::Asin, -x, func(-x), ulp_tolerance);
      }
    };
    for (double x : INPUTS)
      check_both_signs(x);

    // 16 internal interval transitions x_j = 1 - (2*j + 1) / 64 (u = (2*j + 1)
    // / 128) and +-1, +-2 ULP neighbors, plus the x^2 = 2^-7 transition:
    for (int j = 0; j < 16; ++j) {
      double x_mid = 1.0 - static_cast<double>(2 * j + 1) * 0x1.0p-6;
      uint64_t mid_bits = FPBits(x_mid).uintval();
      for (int delta = -2; delta <= 2; ++delta)
        check_both_signs(
            FPBits(static_cast<uint64_t>(mid_bits + delta)).get_val());
    }
    uint64_t sqrt_bin0 = FPBits(0x1.6a09e667f3bcdp-4).uintval();
    for (int delta = -2; delta <= 2; ++delta)
      check_both_signs(
          FPBits(static_cast<uint64_t>(sqrt_bin0 + delta)).get_val());
  }

  void test_in_range(double (*func)(double), double ulp_tolerance,
                     bool all_rounding) {
    constexpr uint64_t COUNT = 1'231;
    constexpr uint64_t START = FPBits(0x1.0p-60).uintval();
    constexpr uint64_t STOP = FPBits(1.0).uintval();
    constexpr uint64_t STEP = (STOP - START) / COUNT;

    auto test = [&](mpfr::RoundingMode rounding_mode) {
      mpfr::ForceRoundingMode __r(rounding_mode);
      if (!__r.success)
        return;

      uint64_t fails = 0;
      uint64_t count = 0;
      double mx = 0.0, mr = 0.0;
      double tol = ulp_tolerance;

      auto check = [&](double x) {
        libc_errno = 0;
        double result = func(x);
        ++count;

        if (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(mpfr::Operation::Asin, x, result,
                                               ulp_tolerance, rounding_mode)) {
          ++fails;
          while (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(
              mpfr::Operation::Asin, x, result, tol, rounding_mode)) {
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
        tlog << " Asin failed: " << fails << "/" << count << " tests.\n";
        tlog << "   Max ULPs is at most: " << static_cast<uint64_t>(tol)
             << ".\n";
        EXPECT_MPFR_MATCH(mpfr::Operation::Asin, mx, mr, ulp_tolerance,
                          rounding_mode);
      }
    };

    tlog << " Test Rounding To Nearest...\n";
    test(mpfr::RoundingMode::Nearest);

    if (all_rounding) {
      tlog << " Test Rounding Downward...\n";
      test(mpfr::RoundingMode::Downward);

      tlog << " Test Rounding Upward...\n";
      test(mpfr::RoundingMode::Upward);

      tlog << " Test Rounding Toward Zero...\n";
      test(mpfr::RoundingMode::TowardZero);
    }
  }
};

#define LIST_ASIN_TESTS(suffix, func, ulp_tolerance, all_rounding)             \
  using LlvmLibcAsinTest##suffix = AsinTest;                                   \
  TEST_F(LlvmLibcAsinTest##suffix, TrickyInputs) {                             \
    test_tricky_inputs(&func, ulp_tolerance, all_rounding);                    \
  }                                                                            \
  TEST_F(LlvmLibcAsinTest##suffix, InDoubleRange) {                            \
    test_in_range(&func, ulp_tolerance, all_rounding);                         \
  }                                                                            \
  static_assert(true, "Require semicolon.")

LIST_ASIN_TESTS(Default, LIBC_NAMESPACE::asin,
                /*ulp_tolerance=*/0.5,
                /*all_rounding=*/ALL_ROUNDING);
LIST_ASIN_TESTS(DoubleEval, asin_double_eval,
                /*ulp_tolerance=*/0.5,
                /*all_rounding=*/ALL_ROUNDING);
