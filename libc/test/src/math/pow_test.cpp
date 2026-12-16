//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for pow.
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/pow_double_eval.h"
#include "src/__support/math/pow_double_eval_fast.h"
#include "src/math/pow.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#define TOLERANCE 1
#else
#define TOLERANCE 0
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS

#if defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) ||                               \
    defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#define ALL_ROUNDING false
#else
#define ALL_ROUNDING true
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS ||
       // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;
using LIBC_NAMESPACE::testing::tlog;

LIBC_NOINLINE double pow_double_eval(double x, double y) {
  return LIBC_NAMESPACE::math::double_eval::pow(x, y);
}

LIBC_NOINLINE double pow_double_eval_fast(double x, double y) {
  return LIBC_NAMESPACE::math::double_eval_fast::pow(x, y);
}

LIBC_NOINLINE double pow_double_eval_small(double x, double y) {
  return LIBC_NAMESPACE::math::double_eval_small::pow(x, y);
}

class PowTest : public LIBC_NAMESPACE::testing::FPTest<double> {
public:
  void test_tricky_inputs(double (*func)(double, double), double ulp_tolerance,
                          bool all_rounding) {
    constexpr mpfr::BinaryInput<double> INPUTS[] = {
        {0x1.0853408534085p-2, 0x1.0d148e03bcba8p-1},
        {0x1.65fbd65fbd657p-1, 0x1.f10d148e03bb6p+1},
        {0x1.c046a084d2e12p-1, 0x1.1f9p+12},
        {0x1.ae37ed1670326p-1, 0x1.f967df66a202p-1},
        {0x1.ffffffffffffcp-1, 0x1.fffffffffffffp-2},
        {0x1.f558a88a8aadep-1, 0x1.88ap+12},
        {0x1.e84d32731e593p-1, 0x1.2cb8p+13},
        {0x1.fd98b527935a2p-1, 0x1.71bp+13},
        {0x1.01ff9791c39f9p+0, 0x1.62cc9e927e14ap+16},
        {0x1.01ff3ca3af38bp+0, -0x1.605d9e6a8dce2p+16},
        {0x1.01ff42c5cad93p+0, 0x1.63b5bb6d49873p+16},
        {0x1.01e6666666669p+0, 0x1.fffffffffffffp+15},
        {0x1.4cccccccccccfp+0, 0x1.522aa83fe58f3p-7},
        {0x1.4cccccccccccfp+0, -0x1.522aa83fe58f3p-7},
        {0x1.0808de795fbdcp+0, 0x1.2e6cb06b2fefbp+14},
        // Power-of-2 bases where double(e_x * y) rounds to an integer in
        // [-1074, -1022] while exact e_x * y is not an integer:
        {0x1.0p-1074, 0x1.e735dea121d8fp-1},
        {0x1.0p-1074, 0x1.e735dea121d8ep-1},
        {0x1.0p-1021, 0x1.004030241b145p+0},
        {8.0, -0x1.5555555555555p+8},
        // Near-1 bases with large |y| exercising small-table EXP2_MID_LO and
        // log_x.lo in k_biased:
        {0x1.0800000000001p+0, -0x1.fd1150908f38ap+13},
        {0x1.0814a7318ce0bp+0, 0x1.3f1d5795efe76p+14},
        {0x1.0818a15cc01e2p+0, 0x1.55d1370965f88p+14},
    };

    for (auto input : INPUTS) {
      double x = input.x;
      double y = input.y;
      if (all_rounding) {
        EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Pow, input, func(x, y),
                                       ulp_tolerance);
      } else {
        EXPECT_MPFR_MATCH(mpfr::Operation::Pow, input, func(x, y),
                          ulp_tolerance);
      }
    }

    if (ulp_tolerance < 1.0) {
      // Near-overflow rounding midpoints (within 0.07 ULP of 2^1024 - 2^970):
      constexpr mpfr::BinaryInput<double> OVERFLOW_BOUNDARY_INPUTS[] = {
          {0x1.fa0e9eada3898p-1, -0x1.daf527c2b334dp+15},
          {0x1.09ed410b3ca0ep+0, 0x1.2384763a7c3bep+14},
      };
      for (auto input : OVERFLOW_BOUNDARY_INPUTS) {
        if (all_rounding) {
          EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Pow, input,
                                         func(input.x, input.y), ulp_tolerance);
        } else {
          EXPECT_MPFR_MATCH(mpfr::Operation::Pow, input, func(input.x, input.y),
                            ulp_tolerance);
        }
      }
    }
  }

  void test_in_range(double (*func)(double, double), double ulp_tolerance,
                     bool all_rounding) {
    constexpr uint64_t X_COUNT = 123;
    constexpr uint64_t X_START = FPBits(0.25).uintval();
    constexpr uint64_t X_STOP = FPBits(4.0).uintval();
    constexpr uint64_t X_STEP = (X_STOP - X_START) / X_COUNT;

    constexpr uint64_t Y_COUNT = 137;
    constexpr uint64_t Y_START = FPBits(0.25).uintval();
    constexpr uint64_t Y_STOP = FPBits(4.0).uintval();
    constexpr uint64_t Y_STEP = (Y_STOP - Y_START) / Y_COUNT;

    auto test = [&](mpfr::RoundingMode rounding_mode) {
      mpfr::ForceRoundingMode __r(rounding_mode);
      if (!__r.success)
        return;

      uint64_t fails = 0;
      uint64_t count = 0;
      uint64_t cc = 0;
      double mx = 0.0, my = 0.0, mr = 0.0;
      double tol = ulp_tolerance;

      for (uint64_t i = 0, v = X_START; i <= X_COUNT; ++i, v += X_STEP) {
        double x = FPBits(v).get_val();
        if (FPBits(x).is_inf_or_nan() || x < 0.0)
          continue;

        for (uint64_t j = 0, w = Y_START; j <= Y_COUNT; ++j, w += Y_STEP) {
          double y = FPBits(w).get_val();
          if (FPBits(y).is_inf_or_nan())
            continue;

          double result = func(x, y);
          ++cc;
          ++count;
          mpfr::BinaryInput<double> inputs{x, y};

          if (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(mpfr::Operation::Pow, inputs,
                                                 result, ulp_tolerance,
                                                 rounding_mode)) {
            ++fails;
            while (!TEST_MPFR_MATCH_ROUNDING_SILENTLY(
                mpfr::Operation::Pow, inputs, result, tol, rounding_mode)) {
              mx = x;
              my = y;
              mr = result;

              if (tol > 1000.0)
                break;

              tol *= 2.0;
            }
          }
        }
      }
      if (fails || (count < cc)) {
        tlog << " Pow failed: " << fails << "/" << count << "/" << cc
             << " tests.\n"
             << "   Max ULPs is at most: " << static_cast<uint64_t>(tol)
             << ".\n";
      }
      if (fails) {
        mpfr::BinaryInput<double> inputs{mx, my};
        EXPECT_MPFR_MATCH(mpfr::Operation::Pow, inputs, mr, ulp_tolerance,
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

#define LIST_POW_TESTS(suffix, func, ulp_tolerance, all_rounding)              \
  using LlvmLibcPowTest##suffix = PowTest;                                     \
  TEST_F(LlvmLibcPowTest##suffix, TrickyInputs) {                              \
    test_tricky_inputs(&func, ulp_tolerance, all_rounding);                    \
  }                                                                            \
  TEST_F(LlvmLibcPowTest##suffix, InFloatRange) {                              \
    test_in_range(&func, ulp_tolerance, all_rounding);                         \
  }                                                                            \
  static_assert(true, "Require semicolon.")

LIST_POW_TESTS(Default, LIBC_NAMESPACE::pow, /*ulp_tolerance=*/TOLERANCE + 0.5,
               /*all_rounding=*/ALL_ROUNDING);
LIST_POW_TESTS(DoubleEval, pow_double_eval, /*ulp_tolerance=*/TOLERANCE + 0.5,
               /*all_rounding=*/ALL_ROUNDING);
LIST_POW_TESTS(DoubleEvalFast, pow_double_eval_fast, /*ulp_tolerance=*/1.5,
               /*all_rounding=*/false);
LIST_POW_TESTS(DoubleEvalSmall, pow_double_eval_small, /*ulp_tolerance=*/1.5,
               /*all_rounding=*/false);
