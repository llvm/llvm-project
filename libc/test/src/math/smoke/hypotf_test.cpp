//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke tests for hypotf.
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
#include "src/__support/math/hypotf_double_eval.h"
#include "src/__support/math/hypotf_float_eval.h"
#include "src/__support/math/hypotf_integer_eval.h"
#include "src/math/hypotf.h"

#if LIBC_HAS_CONSTANT_EVALUATION
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf(3.0f, 4.0f) == 5.0f);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<float>(
        LIBC_NAMESPACE::math::integer_eval::hypotf(
            LIBC_NAMESPACE::fputil::FPBits<float>(uint32_t(3)).get_val(),
            LIBC_NAMESPACE::fputil::FPBits<float>(uint32_t(4)).get_val()))
        .uintval() == uint32_t(5));
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<float>(
        LIBC_NAMESPACE::math::integer_eval::hypotf(
            LIBC_NAMESPACE::fputil::FPBits<float>(uint32_t(1)).get_val(),
            LIBC_NAMESPACE::fputil::FPBits<float>(uint32_t(1)).get_val()))
        .uintval() == uint32_t(1));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf(0x1.fffffep+127f,
                                                         1.0f) ==
              0x1.fffffep+127f);
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf(0x1.6a09e6p+127f,
                                                         0x1.6a09e4p+127f) ==
              0x1.fffffep+127f);
#endif // LIBC_HAS_CONSTANT_EVALUATION

LIBC_NOINLINE float hypotf_double_eval(float x, float y) {
  return LIBC_NAMESPACE::math::double_eval::hypotf(x, y);
}

LIBC_NOINLINE float hypotf_float_eval(float x, float y) {
  return LIBC_NAMESPACE::math::float_eval::hypotf(x, y);
}

LIBC_NOINLINE float hypotf_integer_eval(float x, float y) {
  return LIBC_NAMESPACE::math::integer_eval::hypotf(x, y);
}

LIBC_NOINLINE float hypotf_fputil(float x, float y) {
  return LIBC_NAMESPACE::fputil::hypot<float>(x, y);
}

class HypotfSmokeTest : public HypotTestTemplate<float> {
public:
  void test_underflow_boundary(Func func) {
    // Subnormal inputs whose exact hypotf is just below min_normal (2^-126):
    // - b_lo = 3000 * 2^-149: rounds to min_normal in subnormal 23-bit
    //   FE_TONEAREST, but stays < min_normal in 24-bit unbounded rounding, so
    //   FE_UNDERFLOW is raised in BOTH boundary modes.
    // - b_hi = 4000 * 2^-149: reaches min_normal in 24-bit unbounded
    //   FE_TONEAREST, so FE_UNDERFLOW is raised ONLY in BEFORE_ROUNDING mode.
    const float b_lo =
        LIBC_NAMESPACE::fputil::FPBits<float>(uint32_t(3000)).get_val();
    const float b_hi =
        LIBC_NAMESPACE::fputil::FPBits<float>(uint32_t(4000)).get_val();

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
    {
      LIBC_NAMESPACE::fputil::testing::ForceRoundingMode rounding(
          LIBC_NAMESPACE::fputil::testing::RoundingMode::Upward);
      if (rounding.success) {
        const float b_below =
            LIBC_NAMESPACE::fputil::FPBits<float>(uint32_t(4095)).get_val();
        const float b_above =
            LIBC_NAMESPACE::fputil::FPBits<float>(uint32_t(4096)).get_val();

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
        EXPECT_FP_EQ(min_normal, func(max_denormal, b_below));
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
        EXPECT_FP_EQ(0x1.000002p-126f, func(max_denormal, b_above));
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
  }

  void test_overflow_boundary(Func func) {
    // Three overflow intervals near FLT_MAX = 0x1.fffffep+127f:
    // - (0x1.6a09e6p+127f, 0x1.6a09e4p+127f): in (FLT_MAX, FLT_MAX + ulp/2).
    // - (0x1.6a09e6p+127f, 0x1.6a09e6p+127f): in (FLT_MAX + ulp/2, 2^128).
    // - (max_normal, max_normal): > 2^128 (overflows in all rounding modes).
    constexpr float X_OVF = 0x1.6a09e6p+127f;
    constexpr float Y_BELOW_MID = 0x1.6a09e4p+127f;

    EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(max_normal, max_normal),
                                FE_OVERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);
    EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(X_OVF, X_OVF),
                                FE_OVERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);
    EXPECT_FP_EQ(max_normal, func(X_OVF, Y_BELOW_MID));
    EXPECT_MATH_ERRNO(0);
    EXPECT_FP_EQ(max_normal, func(max_normal, 1.0f));
    EXPECT_MATH_ERRNO(0);

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    {
      LIBC_NAMESPACE::fputil::testing::ForceRoundingMode rounding(
          LIBC_NAMESPACE::fputil::testing::RoundingMode::Upward);
      if (rounding.success) {
        EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(X_OVF, Y_BELOW_MID),
                                    FE_OVERFLOW | FE_INEXACT);
        EXPECT_MATH_ERRNO(ERANGE);
        EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(max_normal, 1.0f),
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
        EXPECT_FP_EQ(max_normal, func(X_OVF, X_OVF));
        EXPECT_MATH_ERRNO(0);
      }
    }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  }

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz_mode(Func func) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ);

    EXPECT_FP_EQ(0.0f, func(min_denormal, min_denormal));
    EXPECT_FP_EQ(0.0f, func(min_denormal, max_denormal));
    EXPECT_FP_EQ(0.0f, func(max_denormal, min_denormal));
    EXPECT_FP_EQ(0x1.6a09e4p-126f, func(max_denormal, max_denormal));
  }

  void test_daz_mode(Func func) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::DAZ);

    EXPECT_FP_EQ(0.0f, func(min_denormal, min_denormal));
    EXPECT_FP_EQ(0.0f, func(min_denormal, max_denormal));
    EXPECT_FP_EQ(0.0f, func(max_denormal, min_denormal));
    EXPECT_FP_EQ(0.0f, func(max_denormal, max_denormal));
  }

  void test_ftzdaz_mode(Func func) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(LIBC_NAMESPACE::testing::FTZ |
                                               LIBC_NAMESPACE::testing::DAZ);

    EXPECT_FP_EQ(0.0f, func(min_denormal, min_denormal));
    EXPECT_FP_EQ(0.0f, func(min_denormal, max_denormal));
    EXPECT_FP_EQ(0.0f, func(max_denormal, min_denormal));
    EXPECT_FP_EQ(0.0f, func(max_denormal, max_denormal));
  }

  void test_ftz_daz_normal(Func func) {
    const unsigned modes[] = {
        LIBC_NAMESPACE::testing::FTZ, LIBC_NAMESPACE::testing::DAZ,
        LIBC_NAMESPACE::testing::FTZ | LIBC_NAMESPACE::testing::DAZ};
    for (unsigned mode : modes) {
      LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(mode);
      EXPECT_FP_EQ(0x1.6a09e6p-126f, func(0x1.0p-126f, 0x1.0p-126f));
      EXPECT_FP_EQ(0x1.1e3778p-125f, func(0x1.fffffep-126f, 0x1.0p-126f));
      EXPECT_FP_EQ(0x1.6a0a12p-120f, func(0x1.0p-120f, 0x1.00003ep-120f));
    }
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#define LIST_HYPOTF_SMOKE_TESTS(suffix, func)                                  \
  using LlvmLibcHypotfTest##suffix = HypotfSmokeTest;                          \
  TEST_F(LlvmLibcHypotfTest##suffix, SpecialNumbers) {                         \
    test_special_numbers(&func);                                               \
    test_underflow_boundary(&func);                                            \
    test_overflow_boundary(&func);                                             \
  }

LIST_HYPOTF_SMOKE_TESTS(Default, LIBC_NAMESPACE::hypotf)
LIST_HYPOTF_SMOKE_TESTS(DoubleEval, hypotf_double_eval)
LIST_HYPOTF_SMOKE_TESTS(FloatEval, hypotf_float_eval)
LIST_HYPOTF_SMOKE_TESTS(IntegerEval, hypotf_integer_eval)
LIST_HYPOTF_SMOKE_TESTS(FPUtil, hypotf_fputil)

#ifdef LIBC_TEST_FTZ_DAZ
#define LIST_HYPOTF_FTZ_DAZ_TESTS(suffix, func)                                \
  TEST_F(LlvmLibcHypotfTest##suffix, FTZMode) { test_ftz_mode(&func); }        \
  TEST_F(LlvmLibcHypotfTest##suffix, DAZMode) { test_daz_mode(&func); }        \
  TEST_F(LlvmLibcHypotfTest##suffix, FTZDAZMode) { test_ftzdaz_mode(&func); }

LIST_HYPOTF_FTZ_DAZ_TESTS(Default, LIBC_NAMESPACE::hypotf)
LIST_HYPOTF_FTZ_DAZ_TESTS(DoubleEval, hypotf_double_eval)
TEST_F(LlvmLibcHypotfTestDefault, FTZDAZNormal) {
  test_ftz_daz_normal(&LIBC_NAMESPACE::hypotf);
}
TEST_F(LlvmLibcHypotfTestDoubleEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypotf_double_eval);
}
TEST_F(LlvmLibcHypotfTestFloatEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypotf_float_eval);
}
TEST_F(LlvmLibcHypotfTestIntegerEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypotf_integer_eval);
}
#endif // LIBC_TEST_FTZ_DAZ
