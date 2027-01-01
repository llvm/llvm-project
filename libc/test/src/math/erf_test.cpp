//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unittests for erf.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/erf_double_eval.h"
#include "src/__support/math/erf_double_eval_fast.h"
#include "src/__support/math/erf_double_eval_small.h"
#include "src/math/erf.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#define ULP_TOLERANCE 1.0
#define DIR_ULP_TOLERANCE 2.0
#else
#define ULP_TOLERANCE 0.5
#define DIR_ULP_TOLERANCE 0.5
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS

#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#define ALL_ROUNDING false
#else
#define ALL_ROUNDING true
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;
using LIBC_NAMESPACE::testing::tlog;

LIBC_NOINLINE double erf_double_eval(double x) {
  return LIBC_NAMESPACE::math::double_eval::erf(x);
}

LIBC_NOINLINE double erf_double_eval_fast(double x) {
  return LIBC_NAMESPACE::math::double_eval_fast::erf(x);
}

LIBC_NOINLINE double erf_double_eval_small(double x) {
  return LIBC_NAMESPACE::math::double_eval_small::erf(x);
}

class ErfTest : public LIBC_NAMESPACE::testing::FPTest<double> {
public:
  void test_special_numbers(double (*func)(double)) {
    EXPECT_FP_EQ(aNaN, func(aNaN));
    EXPECT_FP_EQ_ALL_ROUNDING(1.0, func(inf));
    EXPECT_FP_EQ_ALL_ROUNDING(-1.0, func(neg_inf));
    EXPECT_FP_EQ_ALL_ROUNDING(0.0, func(0.0));
    EXPECT_FP_EQ_ALL_ROUNDING(-0.0, func(-0.0));
  }

  void test_tricky_inputs(double (*func)(double), double ulp_tolerance,
                          double dir_ulp_tolerance, bool all_rounding) {
    constexpr uint64_t INPUTS[] = {
        0x0000'0000'0000'0001ULL, // min_denormal = 0x1.0p-1074
        0x000c'2187'f7d0'ae75ULL, // 108-bit subnormal hard-to-round input
        0x000e'2dfc'48da'77b4ULL, // 0x1.c5bf891b4ef68p-1023 (underflow)
        0x000e'2dfc'48da'77b5ULL, // 0x1.c5bf891b4ef6ap-1023 (underflow bound)
        0x000e'2dfc'48da'77b6ULL, // 0x1.c5bf891b4ef6cp-1023 (min normal out)
        0x000f'ffff'ffff'ffffULL, // max_denormal
        0x0010'0000'0000'0000ULL, // min_normal = 0x1.0p-1022
        0x3c18'430f'efa1'5ceaULL, // 0x1.8430fefa15ceap-62 (108-bit small input)
        0x3c1f'ffff'ffff'ffffULL, // SMALL_CR_BOUND - 1 ulp
        0x3c20'0000'0000'0000ULL, // 0x1.0p-61 (SMALL_CR_BOUND)
        0x3c20'0000'0000'0001ULL, // SMALL_CR_BOUND + 1 ulp
        0x3c28'430f'efa1'5ceaULL, // 0x1.8430fefa15ceap-61
        0x3da5'1f31'82ed'b17aULL, // 0x1.51f3182edb17ap-36 (114-bit input)
        0x3e3f'ffff'ffff'ffffULL, // SMALL_FAST_BOUND - 1 ulp
        0x3e40'0000'0000'0000ULL, // 0x1.0p-27 (SMALL_FAST_BOUND)
        0x3e40'0000'0000'0001ULL, // SMALL_FAST_BOUND + 1 ulp
        0x3f9f'ffff'ffff'ffffULL, // 0x1.fffffffffffffp-6 (< 1/32)
        0x3fa0'0000'0000'0000ULL, // 0x1.0p-5 (1/32)
        0x3fa0'0000'0000'0001ULL, // 1/32 + 1 ulp
        0x3faf'fb7b'4d67'a854ULL, // 0x1.ffb7b4d67a854p-5
        0x3fb0'0000'0000'0000ULL, // 0x1.0p-4 (1/16)
        0x3fbf'ffff'ffff'ffffULL, // 1/8 - 1 ulp
        0x3fc0'0000'0000'0000ULL, // 0x1.0p-3 (1/8)
        0x3fc0'0000'0000'0001ULL, // 1/8 + 1 ulp
        0x3fcf'01f0'79ee'1dfaULL, // 0x1.f01f079ee1dfap-3
        0x3fd5'4248'70e5'ed42ULL, // 0x1.5424870e5ed42p-2
        0x3fdf'ffff'ffff'ffffULL, // 0.5 - 1 ulp
        0x3fe0'0000'0000'0000ULL, // 0.5
        0x3fe0'0000'0000'0001ULL, // 0.5 + 1 ulp
        0x3fe3'7dc2'26b8'a97eULL, // 0x1.37dc226b8a97ep-1
        0x3fef'ffff'ffff'ffffULL, // 1.0 - 1 ulp
        0x3ff0'0000'0000'0000ULL, // 1.0
        0x3ff0'0000'0000'0001ULL, // 1.0 + 1 ulp
        0x3ff7'dc22'6b8a'97e0ULL, // ~1.491
        0x3fff'eb85'1eb8'51ecULL, // ~1.995 (double_eval_small interval
                                  // boundary)
        0x4002'3d62'1672'7a52ULL, // ~2.28
        0x4010'45f3'06dc'9c88ULL, // ~4.068
        0x4017'afb4'8dc9'6626ULL, // 0x1.7afb48dc96626p+2 (last < 1 in RN)
        0x4017'afb4'8dc9'6627ULL, // 0x1.7afb48dc96627p+2 (SAT_BOUND)
        0x4017'afb4'8dc9'6628ULL, // SAT_BOUND + 1 ulp
    };
    auto check_mode = [&](mpfr::RoundingMode mode, double tol) {
      mpfr::ForceRoundingMode __r(mode);
      if (!__r.success)
        return;
      for (uint64_t u : INPUTS) {
        double x = FPBits(u).get_val();
        EXPECT_MPFR_MATCH(mpfr::Operation::Erf, x, func(x), tol, mode);
        EXPECT_MPFR_MATCH(mpfr::Operation::Erf, -x, func(-x), tol, mode);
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
    constexpr uint64_t START = FPBits(0x1.0p-65).uintval();
    constexpr uint64_t STOP = FPBits(8.0).uintval();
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
        if (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(mpfr::Operation::Erf, x, result,
                                               mode_tol, rounding_mode)) {
          ++fails;
          while (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(
              mpfr::Operation::Erf, x, result, tol, rounding_mode)) {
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
        tlog << " Erf failed: " << fails << "/" << count << "/" << cc
             << " tests.\n";
        tlog << "   Max ULPs is at most: " << static_cast<uint64_t>(tol)
             << ".\n";
        EXPECT_MPFR_MATCH(mpfr::Operation::Erf, mx, mr, mode_tol,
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

#define LIST_ERF_TESTS(suffix, func, ulp_tolerance, dir_ulp_tolerance,         \
                       all_rounding)                                           \
  using LlvmLibcErfTest##suffix = ErfTest;                                     \
  TEST_F(LlvmLibcErfTest##suffix, SpecialNumbers) {                            \
    test_special_numbers(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcErfTest##suffix, TrickyInputs) {                              \
    test_tricky_inputs(&func, ulp_tolerance, dir_ulp_tolerance, all_rounding); \
  }                                                                            \
  TEST_F(LlvmLibcErfTest##suffix, InDoubleRange) {                             \
    test_in_range(&func, ulp_tolerance, dir_ulp_tolerance, all_rounding);      \
  }                                                                            \
  static_assert(true, "Require semicolon.")

LIST_ERF_TESTS(Default, LIBC_NAMESPACE::erf,
               /*ulp_tolerance=*/ULP_TOLERANCE,
               /*dir_ulp_tolerance=*/DIR_ULP_TOLERANCE,
               /*all_rounding=*/ALL_ROUNDING);
LIST_ERF_TESTS(DoubleEval, erf_double_eval,
               /*ulp_tolerance=*/0.5,
               /*dir_ulp_tolerance=*/0.5,
               /*all_rounding=*/ALL_ROUNDING);
LIST_ERF_TESTS(DoubleEvalFast, erf_double_eval_fast,
               /*ulp_tolerance=*/1.0,
               /*dir_ulp_tolerance=*/2.0,
               /*all_rounding=*/ALL_ROUNDING);
LIST_ERF_TESTS(DoubleEvalSmall, erf_double_eval_small,
               /*ulp_tolerance=*/1.0,
               /*dir_ulp_tolerance=*/2.0,
               /*all_rounding=*/ALL_ROUNDING);
