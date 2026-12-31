//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for atan2.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/common.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/atan2_double_eval.h"
#include "src/__support/math/atan2_double_eval_fast.h"
#include "src/math/atan2.h"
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

LIBC_NOINLINE double atan2_double_eval(double y, double x) {
  return LIBC_NAMESPACE::math::double_eval::atan2(y, x);
}

LIBC_NOINLINE double atan2_double_eval_fast(double y, double x) {
  return LIBC_NAMESPACE::math::double_eval_fast::atan2(y, x);
}

LIBC_NOINLINE double atan2_double_eval_small(double y, double x) {
  return LIBC_NAMESPACE::math::double_eval_small::atan2(y, x);
}

class Atan2Test : public LIBC_NAMESPACE::testing::FPTest<double> {
public:
  void test_tricky_inputs(double (*func)(double, double), double ulp_tolerance,
                          double dir_ulp_tolerance, bool all_rounding) {
    mpfr::BinaryInput<double> inputs[] = {
        // Hard-to-round main range and special pairs:
        {0x1.0853408534085p-2, 0x1.e7b54166c6126p-2},
        {FPBits::inf().get_val(), 0x0.0000000000001p-1022},
        // 205-bit small-ratio worst cases (Tier 3 Frac256):
        {0x1.8000000000003p-51, 0x1.0000000000003p+0},
        {0x1.7fffffffffffdp-51, 0x1.ffffffffffffap-1},
        {0x1.8000000000006p-51, 0x1.0000000000006p-1},
        // Near-underflow ratio (regression against spurious FE_UNDERFLOW):
        {0x1.80c546cceff09p-970, 0x1.8ac3a9d80d4e5p-918},
        // Exact quotients, subnormals, and 2^-1022 tininess boundaries:
        {0x1.0p-106, 1.0},
        {0x1.0p-500, 0x1.0p+522},
        {0x1.fffffffffffffp-501, 0x1.0p+522},
        {0x1.0p-500, 0x1.0p+575},
        {0x0.0000000000003p-1022, 2.0},
        {0x0.0000000000001p-1022, 0x0.0000000000001p-1022},
        {0x0.0000000000001p-1022, 0x0.fffffffffffffp-1022},
        {0x1.fffffffffffffp+1023, 0x1.fffffffffffffp+1023},
        {0x1.0p-1000, 0x1.0p+1000},
        // Interval and binade transitions (exp_diff = 0, 4, 5, 7, 8, 28, 55,
        // 56):
        {0x1.0000000000003p-10, 0x1.0000000000003p+0},
        {0x1.0p-4, 1.0},
        {0x1.0p-5, 1.0},
        {0x1.0p-7, 1.0},
        {0x1.0p-8, 1.0},
        {0x1.0p-28, 1.0},
        {0x1.0p-55, 1.0},
        {0x1.0p-56, 1.0},
    };

    auto check_mode = [&](mpfr::RoundingMode mode, double tol) {
      mpfr::ForceRoundingMode __r(mode);
      if (!__r.success)
        return;
      for (mpfr::BinaryInput<double> input : inputs) {
        double y = input.x;
        double x = input.y;
        EXPECT_MPFR_MATCH(mpfr::Operation::Atan2, input, func(y, x), tol, mode);
        input.x = -y;
        EXPECT_MPFR_MATCH(mpfr::Operation::Atan2, input, func(-y, x), tol,
                          mode);
        input.y = -x;
        EXPECT_MPFR_MATCH(mpfr::Operation::Atan2, input, func(-y, -x), tol,
                          mode);
        input.x = y;
        EXPECT_MPFR_MATCH(mpfr::Operation::Atan2, input, func(y, -x), tol,
                          mode);
      }
    };
    check_mode(mpfr::RoundingMode::Nearest, ulp_tolerance);
    if (all_rounding) {
      check_mode(mpfr::RoundingMode::Downward, dir_ulp_tolerance);
      check_mode(mpfr::RoundingMode::Upward, dir_ulp_tolerance);
      check_mode(mpfr::RoundingMode::TowardZero, dir_ulp_tolerance);
    }
  }

  void test_in_range(double (*func)(double, double), double ulp_tolerance,
                     double dir_ulp_tolerance, bool all_rounding) {
    constexpr uint64_t Y_COUNT = 123;
    constexpr uint64_t Y_START = FPBits(0x1.0p-20).uintval();
    constexpr uint64_t Y_STOP = FPBits(0x1.0p+20).uintval();
    constexpr uint64_t Y_STEP = (Y_STOP - Y_START) / Y_COUNT;

    constexpr uint64_t X_COUNT = 137;
    constexpr uint64_t X_START = FPBits(0x1.0p-20).uintval();
    constexpr uint64_t X_STOP = FPBits(0x1.0p+20).uintval();
    constexpr uint64_t X_STEP = (X_STOP - X_START) / X_COUNT;

    auto test = [&](mpfr::RoundingMode rounding_mode, double mode_tol) {
      mpfr::ForceRoundingMode __r(rounding_mode);
      if (!__r.success)
        return;

      uint64_t fails = 0;
      uint64_t count = 0;
      double failed_y = 0.0, failed_x = 0.0, failed_r = 0.0;
      double tol = mode_tol;

      for (uint64_t i = 0, v = Y_START; i <= Y_COUNT; ++i, v += Y_STEP) {
        double y = FPBits(v).get_val();
        if (FPBits(v).is_inf_or_nan())
          continue;
        if (i & 1)
          y = -y;

        for (uint64_t j = 0, w = X_START; j <= X_COUNT; ++j, w += X_STEP) {
          double x = FPBits(w).get_val();
          if (FPBits(w).is_inf_or_nan())
            continue;
          if (j & 1)
            x = -x;

          double result = func(y, x);
          ++count;
          mpfr::BinaryInput<double> inputs{y, x};

          if (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(mpfr::Operation::Atan2, inputs,
                                                 result, mode_tol,
                                                 rounding_mode)) {
            ++fails;
            while (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(
                mpfr::Operation::Atan2, inputs, result, tol, rounding_mode)) {
              failed_y = y;
              failed_x = x;
              failed_r = result;

              if (tol > 1000.0)
                break;

              tol *= 2.0;
            }
          }
        }
      }
      if (fails) {
        tlog << " Atan2 failed: " << fails << "/" << count << " tests.\n"
             << "   Max ULPs is at most: " << static_cast<uint64_t>(tol)
             << ".\n";
        mpfr::BinaryInput<double> inputs{failed_y, failed_x};
        EXPECT_MPFR_MATCH(mpfr::Operation::Atan2, inputs, failed_r, mode_tol,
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

#define LIST_ATAN2_TESTS(suffix, func, ulp_tolerance, dir_ulp_tolerance,       \
                         all_rounding)                                         \
  using LlvmLibcAtan2Test##suffix = Atan2Test;                                 \
  TEST_F(LlvmLibcAtan2Test##suffix, TrickyInputs) {                            \
    test_tricky_inputs(&func, ulp_tolerance, dir_ulp_tolerance, all_rounding); \
  }                                                                            \
  TEST_F(LlvmLibcAtan2Test##suffix, InDoubleRange) {                           \
    test_in_range(&func, ulp_tolerance, dir_ulp_tolerance, all_rounding);      \
  }                                                                            \
  static_assert(true, "Require semicolon.")

LIST_ATAN2_TESTS(Default, LIBC_NAMESPACE::atan2,
                 /*ulp_tolerance=*/TOLERANCE + 0.5,
                 /*dir_ulp_tolerance=*/TOLERANCE + 0.5,
                 /*all_rounding=*/ALL_ROUNDING);
LIST_ATAN2_TESTS(DoubleEval, atan2_double_eval,
                 /*ulp_tolerance=*/0.5,
                 /*dir_ulp_tolerance=*/0.5,
                 /*all_rounding=*/ALL_ROUNDING_EVAL);
LIST_ATAN2_TESTS(DoubleEvalFast, atan2_double_eval_fast,
                 /*ulp_tolerance=*/1.0,
                 /*dir_ulp_tolerance=*/2.0,
                 /*all_rounding=*/ALL_ROUNDING_EVAL);
LIST_ATAN2_TESTS(DoubleEvalSmall, atan2_double_eval_small,
                 /*ulp_tolerance=*/1.0,
                 /*dir_ulp_tolerance=*/2.0,
                 /*all_rounding=*/ALL_ROUNDING_EVAL);
