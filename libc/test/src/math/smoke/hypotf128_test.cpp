//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke unit tests for hypotf128.
///
//===----------------------------------------------------------------------===//

#include "HypotTest.h"

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/float128.h"
#include "src/__support/integer_literals.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/math/hypotf128_double_eval.h"
#include "src/__support/math/hypotf128_float_eval.h"
#include "src/__support/math/hypotf128_integer_eval.h"
#include "src/math/hypotf128.h"

using LIBC_NAMESPACE::operator""_u128;

#ifndef LIBC_TYPES_HAS_NATIVE_FLOAT128
using float128 = LIBC_NAMESPACE::fputil::Float128;
#endif // LIBC_TYPES_HAS_NATIVE_FLOAT128

#if LIBC_HAS_CONSTANT_EVALUATION
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf128(
                  LIBC_NAMESPACE::fputil::Float128(3.0),
                  LIBC_NAMESPACE::fputil::Float128(4.0)) ==
              LIBC_NAMESPACE::fputil::Float128(5.0));
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
        LIBC_NAMESPACE::math::integer_eval::hypotf128(
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x00000000'00000000'00000000'00000003_u128)
                .get_val(),
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x00000000'00000000'00000000'00000004_u128)
                .get_val()))
        .uintval() == 0x00000000'00000000'00000000'00000005_u128);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
        LIBC_NAMESPACE::math::integer_eval::hypotf128(
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x00006000'00000000'00000000'00000000_u128)
                .get_val(),
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x00008000'00000000'00000000'00000000_u128)
                .get_val()))
        .uintval() == 0x0000a000'00000000'00000000'00000000_u128);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
        LIBC_NAMESPACE::math::integer_eval::hypotf128(
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x406f0000'00000000'01000000'00000000_u128)
                .get_val(),
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x40370000'00000000'00800000'00000000_u128)
                .get_val()))
        .uintval() == 0x406f0000'00000000'01000000'00000000_u128);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
        LIBC_NAMESPACE::math::integer_eval::hypotf128(
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x00000000'00000000'00000000'00000001_u128)
                .get_val(),
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x00000000'00000000'00000000'00000001_u128)
                .get_val()))
        .uintval() == 0x00000000'00000000'00000000'00000001_u128);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
        LIBC_NAMESPACE::math::integer_eval::hypotf128(
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x0000ffff'ffffffff'ffffffff'ffffffff_u128)
                .get_val(),
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x0000ffff'ffffffff'ffffffff'ffffffff_u128)
                .get_val()))
        .uintval() == 0x00016a09'e667f3bc'c908b2fb'1366ea94_u128);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
        LIBC_NAMESPACE::math::integer_eval::hypotf128(
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x00010000'00000000'00000000'00000000_u128)
                .get_val(),
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x00010000'00000000'00000000'00000000_u128)
                .get_val()))
        .uintval() == 0x00016a09'e667f3bc'c908b2fb'1366ea95_u128);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
        LIBC_NAMESPACE::math::integer_eval::hypotf128(
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x7ffeffff'ffffffff'ffffffff'ffffffff_u128)
                .get_val(),
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x7fc50000'00000000'00000000'00000000_u128)
                .get_val()))
        .uintval() == 0x7ffeffff'ffffffff'ffffffff'ffffffff_u128);
static_assert(
    LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
        LIBC_NAMESPACE::math::integer_eval::hypotf128(
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x406fb000'00000000'02400000'00000000_u128)
                .get_val(),
            LIBC_NAMESPACE::fputil::FPBits<LIBC_NAMESPACE::fputil::Float128>(
                0x40382000'00000000'00c00000'00000000_u128)
                .get_val()))
        .uintval() == 0x406fb000'00000000'02400000'00000002_u128);
#endif // LIBC_HAS_CONSTANT_EVALUATION

LIBC_NOINLINE static float128 hypotf128_double_eval(float128 x, float128 y) {
  using LIBC_NAMESPACE::fputil::Float128;
  return LIBC_NAMESPACE::cpp::bit_cast<float128>(
      LIBC_NAMESPACE::math::double_eval::hypotf128(
          LIBC_NAMESPACE::cpp::bit_cast<Float128>(x),
          LIBC_NAMESPACE::cpp::bit_cast<Float128>(y)));
}

LIBC_NOINLINE static float128 hypotf128_float_eval(float128 x, float128 y) {
  using LIBC_NAMESPACE::fputil::Float128;
  return LIBC_NAMESPACE::cpp::bit_cast<float128>(
      LIBC_NAMESPACE::math::float_eval::hypotf128(
          LIBC_NAMESPACE::cpp::bit_cast<Float128>(x),
          LIBC_NAMESPACE::cpp::bit_cast<Float128>(y)));
}

LIBC_NOINLINE static float128 hypotf128_integer_eval(float128 x, float128 y) {
  using LIBC_NAMESPACE::fputil::Float128;
  return LIBC_NAMESPACE::cpp::bit_cast<float128>(
      LIBC_NAMESPACE::math::integer_eval::hypotf128(
          LIBC_NAMESPACE::cpp::bit_cast<Float128>(x),
          LIBC_NAMESPACE::cpp::bit_cast<Float128>(y)));
}

class Hypotf128SmokeTest : public HypotTestTemplate<float128> {
public:
  void test_edge_cases(Func func) {
    using FPBits = LIBC_NAMESPACE::fputil::FPBits<float128>;

    // Exact midpoint with even lower neighbor:
    //   a = 2^112 + 2^56, b = 2^56 + 1/2,
    //   sqrt(a^2 + b^2) = 2^112 + 2^56 + 1/2.
    float128 mid_even_a =
        FPBits(0x406f0000'00000000'01000000'00000000_u128).get_val();
    float128 mid_even_b =
        FPBits(0x40370000'00000000'00800000'00000000_u128).get_val();
    float128 mid_even_lo = mid_even_a;
    [[maybe_unused]] float128 mid_even_hi =
        FPBits(0x406f0000'00000000'01000000'00000001_u128).get_val();
    EXPECT_FP_EQ_ALL_ROUNDING(mid_even_lo, mid_even_hi, mid_even_lo,
                              mid_even_lo, func(mid_even_a, mid_even_b));

    // Exact midpoint with odd lower neighbor:
    //   a = 27 * 2^108 + 9 * 2^54, b = 9 * 2^54 + 3/2,
    //   sqrt(a^2 + b^2) = 27 * 2^108 + 9 * 2^54 + 1 + 1/2.
    float128 mid_odd_a =
        FPBits(0x406fb000'00000000'02400000'00000000_u128).get_val();
    float128 mid_odd_b =
        FPBits(0x40382000'00000000'00c00000'00000000_u128).get_val();
    [[maybe_unused]] float128 mid_odd_lo =
        FPBits(0x406fb000'00000000'02400000'00000001_u128).get_val();
    float128 mid_odd_hi =
        FPBits(0x406fb000'00000000'02400000'00000002_u128).get_val();
    EXPECT_FP_EQ_ALL_ROUNDING(mid_odd_hi, mid_odd_hi, mid_odd_lo, mid_odd_lo,
                              func(mid_odd_a, mid_odd_b));

    // Overflow at the large exponent difference boundary (dn = 57):
    //   a = max_normal (exp 0x7ffe), b = 2^(16383 - 57) (exp 0x7fc5).
    float128 max_n = FPBits::max_normal().get_val();
    float128 b_dn57 =
        FPBits(0x7fc50000'00000000'00000000'00000000_u128).get_val();
    EXPECT_FP_EQ_ALL_ROUNDING(max_n, inf, max_n, max_n, func(max_n, b_dn57));

    // Overflow must set errno = ERANGE and raise FE_OVERFLOW | FE_INEXACT.
    EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(max_n, max_n),
                                FE_OVERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);

    // Subnormal-to-normal promotion: hypot(max_subnormal, max_subnormal).
    float128 max_sub = FPBits::max_subnormal().get_val();
    float128 min_n = FPBits::min_normal().get_val();
    float128 promo_lo =
        FPBits(0x00016a09'e667f3bc'c908b2fb'1366ea94_u128).get_val();
    [[maybe_unused]] float128 promo_hi =
        FPBits(0x00016a09'e667f3bc'c908b2fb'1366ea95_u128).get_val();
    EXPECT_FP_EQ_ALL_ROUNDING(promo_lo, promo_hi, promo_lo, promo_lo,
                              func(max_sub, max_sub));

    // Smallest subnormal pair: hypot(min_subnormal, min_subnormal).
    float128 min_sub = FPBits::min_subnormal().get_val();
    [[maybe_unused]] float128 two_sub =
        FPBits(0x00000000'00000000'00000000'00000002_u128).get_val();
    EXPECT_FP_EQ_ALL_ROUNDING(min_sub, two_sub, min_sub, min_sub,
                              func(min_sub, min_sub));

    // Exact subnormal Pythagorean triple must not raise FE_UNDERFLOW.
    float128 sub_x =
        FPBits(0x00006000'00000000'00000000'00000000_u128).get_val();
    float128 sub_y =
        FPBits(0x00008000'00000000'00000000'00000000_u128).get_val();
    float128 sub_z =
        FPBits(0x0000a000'00000000'00000000'00000000_u128).get_val();
    {
      LIBC_NAMESPACE::fputil::clear_except(static_cast<int>(FE_ALL_EXCEPT));
      EXPECT_FP_EQ_ALL_ROUNDING(sub_z, func(sub_x, sub_y));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_UNDERFLOW), 0);
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    }

    // Subnormal inputs whose exact hypot lies just below min_normal (2^-16382):
    // With a = max_subnormal = (2^112 - 1) * 2^-16494:
    // - b_lo = 0x0120'0000'0000'0000 * 2^-16494: y = 2^113 - 1, r < 2^113.
    //   Rounds to min_normal in subnormal 112-bit FE_TONEAREST, but stays below
    //   min_normal in 113-bit unbounded rounding, so FE_UNDERFLOW is raised in
    //   both modes.
    // - b_hi = 0x0150'0000'0000'0000 * 2^-16494: y = 2^113 - 1, r >= 2^113.
    //   Reaches min_normal in 113-bit unbounded FE_TONEAREST, so FE_UNDERFLOW
    //   is raised only in BEFORE_ROUNDING mode.
    float128 b_lo =
        FPBits(0x00000000'00000000'01200000'00000000_u128).get_val();
    float128 b_hi =
        FPBits(0x00000000'00000000'01500000'00000000_u128).get_val();

#ifndef LIBC_MATH_HAS_NO_EXCEPT
    constexpr int IEEE_EXCEPT =
        FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;
#endif // !LIBC_MATH_HAS_NO_EXCEPT

    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    EXPECT_FP_EQ(min_n, func(max_sub, b_lo));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                FE_UNDERFLOW | FE_INEXACT);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    EXPECT_FP_EQ(min_n, func(max_sub, b_hi));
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
        float128 b_below_min =
            FPBits(0x00000000'00000000'016a09e6'67f3bcc9_u128).get_val();
        float128 b_above_min =
            FPBits(0x00000000'00000000'016a09e6'67f3bcca_u128).get_val();
        float128 min_n_next =
            FPBits(0x00010000'00000000'00000000'00000001_u128).get_val();

        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        EXPECT_FP_EQ(min_n, func(max_sub, b_below_min));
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
        EXPECT_FP_EQ(min_n, func(max_sub, b_lo));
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
        EXPECT_FP_EQ(min_n_next, func(max_sub, b_above_min));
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
        EXPECT_FP_EQ(max_sub, func(max_sub, b_hi));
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

#ifdef LIBC_TEST_FTZ_DAZ
  void test_ftz_daz_normal(Func func) {
    using FPBits = LIBC_NAMESPACE::fputil::FPBits<float128>;
    float128 min_n =
        FPBits(0x00010000'00000000'00000000'00000000_u128).get_val();
    float128 min_n_sqrt2 =
        FPBits(0x00016a09'e667f3bc'c908b2fb'1366ea95_u128).get_val();
    float128 mid_a =
        FPBits(0x406f0000'00000000'01000000'00000000_u128).get_val();
    float128 mid_b =
        FPBits(0x40370000'00000000'00800000'00000000_u128).get_val();
    const unsigned modes[] = {
        LIBC_NAMESPACE::testing::FTZ, LIBC_NAMESPACE::testing::DAZ,
        LIBC_NAMESPACE::testing::FTZ | LIBC_NAMESPACE::testing::DAZ};
    for (unsigned mode : modes) {
      LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(mode);
      EXPECT_FP_EQ(min_n_sqrt2, func(min_n, min_n));
      EXPECT_FP_EQ(mid_a, func(mid_a, mid_b));
    }
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#define LIST_HYPOTF128_SMOKE_TESTS(suffix, func)                               \
  using LlvmLibcHypotf128Test##suffix = Hypotf128SmokeTest;                    \
  TEST_F(LlvmLibcHypotf128Test##suffix, SpecialNumbers) {                      \
    test_special_numbers(&func);                                               \
    test_edge_cases(&func);                                                    \
  }

LIST_HYPOTF128_SMOKE_TESTS(Default, LIBC_NAMESPACE::hypotf128)
LIST_HYPOTF128_SMOKE_TESTS(DoubleEval, hypotf128_double_eval)
LIST_HYPOTF128_SMOKE_TESTS(FloatEval, hypotf128_float_eval)
LIST_HYPOTF128_SMOKE_TESTS(IntegerEval, hypotf128_integer_eval)

#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcHypotf128TestDefault, FTZDAZNormal) {
  test_ftz_daz_normal(&LIBC_NAMESPACE::hypotf128);
}
TEST_F(LlvmLibcHypotf128TestDoubleEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypotf128_double_eval);
}
TEST_F(LlvmLibcHypotf128TestFloatEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypotf128_float_eval);
}
TEST_F(LlvmLibcHypotf128TestIntegerEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypotf128_integer_eval);
}
#endif // LIBC_TEST_FTZ_DAZ
