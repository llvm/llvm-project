//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke unit tests for hypotf80.
///
//===----------------------------------------------------------------------===//

#include "HypotTest.h"

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/float80.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/math/hypotf80_double_eval.h"
#include "src/__support/math/hypotf80_float_eval.h"
#include "src/__support/math/hypotf80_integer_eval.h"
#include "src/math/hypotf80.h"

static LIBC_CONSTEXPR_DEFAULT float80 make_f80(uint16_t exp, uint64_t sig) {
  using FPBits = LIBC_NAMESPACE::fputil::FPBits<float80>;
  using StorageType = typename FPBits::StorageType;
  return FPBits((static_cast<StorageType>(exp) << 64) |
                static_cast<StorageType>(sig))
      .get_val();
}

#if LIBC_HAS_CONSTANT_EVALUATION
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf80(float80(3.0),
                                                           float80(4.0)) ==
              float80(5.0));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf80(
                  make_f80(0x0000U, 0x3000'0000'0000'0000ULL),
                  make_f80(0x0000U, 0x4000'0000'0000'0000ULL)) ==
              make_f80(0x0000U, 0x5000'0000'0000'0000ULL));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf80(
                  make_f80(0x3fffU, 0xffff'ffff'ffff'ffffULL),
                  make_f80(0x3fe0U, 0xb504'f333'f9de'6484ULL)) ==
              make_f80(0x4000U, 0x8000'0000'0000'0000ULL));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf80(
                  make_f80(0x0000U, 0x0000'0000'0000'0001ULL),
                  make_f80(0x0000U, 0x0000'0000'0000'0001ULL)) ==
              make_f80(0x0000U, 0x0000'0000'0000'0001ULL));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf80(
                  make_f80(0x0000U, 0x7fff'ffff'ffff'ffffULL),
                  make_f80(0x0000U, 0x7fff'ffff'ffff'ffffULL)) ==
              make_f80(0x0001U, 0xb504'f333'f9de'6483ULL));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf80(
                  make_f80(0x0001U, 0x8000'0000'0000'0000ULL),
                  make_f80(0x0001U, 0x8000'0000'0000'0000ULL)) ==
              make_f80(0x0001U, 0xb504'f333'f9de'6484ULL));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf80(
                  make_f80(0x7ffeU, 0xffff'ffff'ffff'ffffULL),
                  make_f80(0x7fddU, 0x8000'0000'0000'0000ULL)) ==
              make_f80(0x7ffeU, 0xffff'ffff'ffff'ffffULL));
static_assert(LIBC_NAMESPACE::math::integer_eval::hypotf80(
                  make_f80(0x403eU, 0x9000'0000'c000'0000ULL),
                  make_f80(0x401eU, 0xc000'0000'8000'0000ULL)) ==
              make_f80(0x403eU, 0x9000'0000'c000'0000ULL));
#endif // LIBC_HAS_CONSTANT_EVALUATION

LIBC_NOINLINE float80 hypotf80_double_eval(float80 x, float80 y) {
  return LIBC_NAMESPACE::math::double_eval::hypotf80(x, y);
}

LIBC_NOINLINE float80 hypotf80_float_eval(float80 x, float80 y) {
  return LIBC_NAMESPACE::math::float_eval::hypotf80(x, y);
}

LIBC_NOINLINE float80 hypotf80_integer_eval(float80 x, float80 y) {
  return LIBC_NAMESPACE::math::integer_eval::hypotf80(x, y);
}

class Hypotf80SmokeTest : public HypotTestTemplate<float80> {
public:
  void test_edge_cases(Func func) {
    using FPBits = LIBC_NAMESPACE::fputil::FPBits<float80>;

    // Exact midpoint with even lower neighbor:
    //   k = 3 * 2^30, a = k^2 + k, b = k + 1/2,
    //   sqrt(a^2 + b^2) = a + 1/2.
    float80 mid_even_a = make_f80(0x403eU, 0x9000'0000'c000'0000ULL);
    float80 mid_even_b = make_f80(0x401eU, 0xc000'0000'8000'0000ULL);
    float80 mid_even_lo = mid_even_a;
    [[maybe_unused]] float80 mid_even_hi =
        make_f80(0x403eU, 0x9000'0000'c000'0001ULL);
    EXPECT_FP_EQ_ALL_ROUNDING(mid_even_lo, mid_even_hi, mid_even_lo,
                              mid_even_lo, func(mid_even_a, mid_even_b));

    // Exact midpoint with odd lower neighbor:
    //   k = 2^31, a = 3 * k^2 + 3 * k, b = 3 * k + 3/2,
    //   sqrt(a^2 + b^2) = (a + 1) + 1/2.
    float80 mid_odd_a = make_f80(0x403eU, 0xc000'0001'8000'0000ULL);
    float80 mid_odd_b = make_f80(0x401fU, 0xc000'0000'c000'0000ULL);
    [[maybe_unused]] float80 mid_odd_lo =
        make_f80(0x403eU, 0xc000'0001'8000'0001ULL);
    float80 mid_odd_hi = make_f80(0x403eU, 0xc000'0001'8000'0002ULL);
    EXPECT_FP_EQ_ALL_ROUNDING(mid_odd_hi, mid_odd_hi, mid_odd_lo, mid_odd_lo,
                              func(mid_odd_a, mid_odd_b));

    // Overflow at the large exponent difference boundary (d = 33):
    //   a = max_normal (exp 0x7ffe), b = 2^(16383 - 33) (exp 0x7fdd).
    float80 max_n = FPBits::max_normal().get_val();
    float80 b_d33 = make_f80(0x7fddU, 0x8000'0000'0000'0000ULL);
    EXPECT_FP_EQ_ALL_ROUNDING(max_n, inf, max_n, max_n, func(max_n, b_d33));

    // Aligned sum S = 2^130 - 4 (sqrt(s_d) rounds to 2.0 in FE_UPWARD):
    // - At exp 0x3fff: carries to 2.0 in RN/RU, stays at 2.0 - 2^-63 in RD/RZ.
    // - At exp 0x7ffe: overflows in RN/RU, stays at max_normal without
    //   FE_OVERFLOW in RD/RZ.
    float80 near2_a = make_f80(0x3fffU, 0xffff'ffff'ffff'ffffULL);
    float80 near2_b = make_f80(0x3fe0U, 0xb504'f333'f9de'6484ULL);
    float80 two_f80 = make_f80(0x4000U, 0x8000'0000'0000'0000ULL);
    EXPECT_FP_EQ_ALL_ROUNDING(two_f80, two_f80, near2_a, near2_a,
                              func(near2_a, near2_b));

    float80 near_ovf_b = make_f80(0x7fdfU, 0xb504'f333'f9de'6484ULL);
    EXPECT_FP_EQ_ALL_ROUNDING(inf, inf, max_n, max_n, func(max_n, near_ovf_b));

    // Near 2^16384 where double sqrt(s_hi) rounds up to 2.0 (exp_inc = 1),
    // while exact sqrt(a^2 + b^2) remains strictly below max_normal:
    // must fall back instead of overflowing.
    float80 max_n_m1 = make_f80(0x7ffeU, 0xffff'ffff'ffff'fffeULL);
    float80 near_max_a1 = make_f80(0x7ffeU, 0xaffe'8892'a77b'21daULL);
    float80 near_max_b1 = make_f80(0x7ffeU, 0xb9e8'9b92'94b4'7317ULL);
    EXPECT_FP_EQ_ALL_ROUNDING(max_n, max_n, max_n_m1, max_n_m1,
                              func(near_max_a1, near_max_b1));

    float80 near_max_a2 = make_f80(0x7ffeU, 0xb896'31a0'c877'316cULL);
    float80 near_max_b2 = make_f80(0x7ffeU, 0xb161'57e2'5285'8815ULL);
    EXPECT_FP_EQ_ALL_ROUNDING(max_n_m1, max_n, max_n_m1, max_n_m1,
                              func(near_max_a2, near_max_b2));

    // Overflow must set errno = ERANGE and raise FE_OVERFLOW | FE_INEXACT.
    EXPECT_FP_EQ_WITH_EXCEPTION(inf, func(max_n, max_n),
                                FE_OVERFLOW | FE_INEXACT);
    EXPECT_MATH_ERRNO(ERANGE);

    // Subnormal-to-normal promotion: hypot(max_subnormal, max_subnormal)
    // = sqrt(2) * (2^63 - 1) * 2^-16445 = 0xb504f333f9de6482.ef73... *
    // 2^-16445.
    float80 max_sub = FPBits::max_subnormal().get_val();
    float80 min_n = FPBits::min_normal().get_val();
    [[maybe_unused]] float80 promo_lo =
        make_f80(0x0001U, 0xb504'f333'f9de'6482ULL);
    float80 promo_hi = make_f80(0x0001U, 0xb504'f333'f9de'6483ULL);
    EXPECT_FP_EQ_ALL_ROUNDING(promo_hi, promo_hi, promo_lo, promo_lo,
                              func(max_sub, max_sub));

    // Smallest subnormal pair: hypot(min_subnormal, min_subnormal).
    float80 min_sub = FPBits::min_subnormal().get_val();
    [[maybe_unused]] float80 two_sub =
        make_f80(0x0000U, 0x0000'0000'0000'0002ULL);
    EXPECT_FP_EQ_ALL_ROUNDING(min_sub, two_sub, min_sub, min_sub,
                              func(min_sub, min_sub));

    // Exact subnormal Pythagorean triple must not raise FE_UNDERFLOW.
    float80 sub_x = make_f80(0x0000U, 0x3000'0000'0000'0000ULL);
    float80 sub_y = make_f80(0x0000U, 0x4000'0000'0000'0000ULL);
    float80 sub_z = make_f80(0x0000U, 0x5000'0000'0000'0000ULL);
    {
      LIBC_NAMESPACE::fputil::clear_except(static_cast<int>(FE_ALL_EXCEPT));
      EXPECT_FP_EQ_ALL_ROUNDING(sub_z, func(sub_x, sub_y));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_UNDERFLOW), 0);
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    }

    // Subnormal inputs whose exact hypot lies just below min_normal (2^-16382):
    // With a = max_subnormal = (2^63 - 1) * 2^-16445:
    // - b_lo = 3'500'000'000 * 2^-16445: y_root = 2^64 - 1, r < 2^64. Rounds to
    //   min_normal in subnormal 63-bit FE_TONEAREST, but stays < min_normal in
    //   64-bit unbounded rounding, so FE_UNDERFLOW is raised in both modes.
    // - b_hi = 4'000'000'000 * 2^-16445: y_root = 2^64 - 1, r >= 2^64. Reaches
    //   min_normal in 64-bit unbounded FE_TONEAREST, so FE_UNDERFLOW is raised
    //   only in BEFORE_ROUNDING mode.
    // - b_below_min = (2^32 - 1) * 2^-16445: strictly below min_normal.
    // - b_above_min = 2^32 * 2^-16445: strictly above min_normal.
    float80 b_lo = make_f80(0x0000U, 3'500'000'000ULL);
    float80 b_hi = make_f80(0x0000U, 4'000'000'000ULL);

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
        float80 b_below_min = make_f80(0x0000U, 0xffff'ffffULL);
        float80 b_above_min = make_f80(0x0000U, 0x1'0000'0000ULL);
        float80 min_n_next = make_f80(0x0001U, 0x8000'0000'0000'0001ULL);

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
    float80 min_n = make_f80(0x0001U, 0x8000'0000'0000'0000ULL);
    float80 min_n_sqrt2 = make_f80(0x0001U, 0xb504'f333'f9de'6484ULL);
    float80 near2_a = make_f80(0x3fffU, 0xffff'ffff'ffff'ffffULL);
    float80 near2_b = make_f80(0x3fe0U, 0xb504'f333'f9de'6484ULL);
    float80 two_f80 = make_f80(0x4000U, 0x8000'0000'0000'0000ULL);
    const unsigned modes[] = {
        LIBC_NAMESPACE::testing::FTZ, LIBC_NAMESPACE::testing::DAZ,
        LIBC_NAMESPACE::testing::FTZ | LIBC_NAMESPACE::testing::DAZ};
    for (unsigned mode : modes) {
      LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(mode);
      EXPECT_FP_EQ(min_n_sqrt2, func(min_n, min_n));
      EXPECT_FP_EQ(two_f80, func(near2_a, near2_b));
    }
  }
#endif // LIBC_TEST_FTZ_DAZ
};

#define LIST_HYPOTF80_SMOKE_TESTS(suffix, func)                                \
  using LlvmLibcHypotf80Test##suffix = Hypotf80SmokeTest;                      \
  TEST_F(LlvmLibcHypotf80Test##suffix, SpecialNumbers) {                       \
    test_special_numbers(&func);                                               \
    test_edge_cases(&func);                                                    \
  }

LIST_HYPOTF80_SMOKE_TESTS(Default, LIBC_NAMESPACE::hypotf80)
LIST_HYPOTF80_SMOKE_TESTS(DoubleEval, hypotf80_double_eval)
LIST_HYPOTF80_SMOKE_TESTS(FloatEval, hypotf80_float_eval)
LIST_HYPOTF80_SMOKE_TESTS(IntegerEval, hypotf80_integer_eval)

#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcHypotf80TestDefault, FTZDAZNormal) {
  test_ftz_daz_normal(&LIBC_NAMESPACE::hypotf80);
}
TEST_F(LlvmLibcHypotf80TestDoubleEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypotf80_double_eval);
}
TEST_F(LlvmLibcHypotf80TestFloatEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypotf80_float_eval);
}
TEST_F(LlvmLibcHypotf80TestIntegerEval, FTZDAZNormal) {
  test_ftz_daz_normal(&hypotf80_integer_eval);
}
#endif // LIBC_TEST_FTZ_DAZ
