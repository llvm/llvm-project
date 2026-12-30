//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for double-double utilities.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/double_double.h"
#include "src/__support/FPUtil/dyadic_float.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/number_pair.h"
#include "src/__support/sign.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/RoundingModeUtils.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::NumberPair;
using LIBC_NAMESPACE::fputil::DoubleDouble;
using LIBC_NAMESPACE::fputil::FloatFloat;
using LIBC_NAMESPACE::fputil::FPBits;
using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
using LIBC_NAMESPACE::fputil::testing::RoundingMode;
using DF256 = LIBC_NAMESPACE::fputil::DyadicFloat<256>;

namespace {

#if LIBC_HAS_CONSTANT_EVALUATION
constexpr auto CONSTEXPR_SPLIT_F =
    LIBC_NAMESPACE::fputil::bit_split(0x1.abcdeep+0f);
static_assert(CONSTEXPR_SPLIT_F.hi + CONSTEXPR_SPLIT_F.lo == 0x1.abcdeep+0f);
static_assert(CONSTEXPR_SPLIT_F.hi == 0x1.abcp+0f);

constexpr auto CONSTEXPR_SPLIT_D =
    LIBC_NAMESPACE::fputil::bit_split(0x1.123456789abcdp+0);
static_assert(CONSTEXPR_SPLIT_D.hi + CONSTEXPR_SPLIT_D.lo ==
              0x1.123456789abcdp+0);
static_assert(CONSTEXPR_SPLIT_D.hi == 0x1.123456p+0);

constexpr auto CONSTEXPR_SPLIT_D6 =
    LIBC_NAMESPACE::fputil::bit_split</*N=*/6>(0x1.123456789abcdp+0);
static_assert(CONSTEXPR_SPLIT_D6.hi + CONSTEXPR_SPLIT_D6.lo ==
              0x1.123456789abcdp+0);

constexpr auto CONSTEXPR_MUL_DD_F =
    LIBC_NAMESPACE::fputil::mul_dd(0x1.000002p+0f, 0x1.000002p+0f);
static_assert(CONSTEXPR_MUL_DD_F.hi == 0x1.000004p+0f);
static_assert(CONSTEXPR_MUL_DD_F.lo == 0x1.0p-46f);

constexpr auto CONSTEXPR_MUL_DD_D =
    LIBC_NAMESPACE::fputil::mul_dd(0x1.0000000000001p+0, 0x1.0000000000001p+0);
static_assert(CONSTEXPR_MUL_DD_D.hi == 0x1.0000000000002p+0);
static_assert(CONSTEXPR_MUL_DD_D.lo == 0x1.0p-104);

constexpr auto CONSTEXPR_DIV_SCALAR_D =
    LIBC_NAMESPACE::fputil::div(1.0, DoubleDouble{0.0, 3.0});
static_assert(CONSTEXPR_DIV_SCALAR_D.hi == 0x1.5555555555555p-2);
static_assert(CONSTEXPR_DIV_SCALAR_D.lo == 0x1.5555555555555p-56);

constexpr auto CONSTEXPR_DIV_FAST_D =
    LIBC_NAMESPACE::fputil::div</*ACCURATE=*/false>(1.0,
                                                    DoubleDouble{0.0, 3.0});
static_assert(CONSTEXPR_DIV_FAST_D.hi == 0x1.5555555555555p-2);
static_assert(CONSTEXPR_DIV_FAST_D.lo == 0x1.5555555555555p-56);

constexpr auto CONSTEXPR_DIV_PAIR_F =
    LIBC_NAMESPACE::fputil::div(FloatFloat{0.0f, 3.0f}, FloatFloat{0.0f, 2.0f});
static_assert(CONSTEXPR_DIV_PAIR_F.hi == 1.5f);
static_assert(CONSTEXPR_DIV_PAIR_F.lo == 0.0f);

// Extreme-exponent constexpr exact_mult where Veltkamp split would overflow:
constexpr auto CONSTEXPR_EXACT_MULT_SCALE_D =
    LIBC_NAMESPACE::fputil::exact_mult(0x1.0p+1000, 0x1.0p-1000);
static_assert(CONSTEXPR_EXACT_MULT_SCALE_D.hi == 1.0);
static_assert(CONSTEXPR_EXACT_MULT_SCALE_D.lo == 0.0);

constexpr auto CONSTEXPR_EXACT_MULT_FULL_D = LIBC_NAMESPACE::fputil::exact_mult(
    0x1.fffffffffffffp+1022, 0x1.fffffffffffffp-1022);
static_assert(CONSTEXPR_EXACT_MULT_FULL_D.hi == 0x1.ffffffffffffep+1);
static_assert(CONSTEXPR_EXACT_MULT_FULL_D.lo == 0x1.0p-104);

constexpr auto CONSTEXPR_EXACT_MULT_SUB_D =
    LIBC_NAMESPACE::fputil::exact_mult(0x1.fffffffffffffp+1023, 0x1.0p-1074);
static_assert(CONSTEXPR_EXACT_MULT_SUB_D.hi == 0x1.fffffffffffffp-51);
static_assert(CONSTEXPR_EXACT_MULT_SUB_D.lo == 0.0);

constexpr auto CONSTEXPR_EXACT_MULT_ZERO_D =
    LIBC_NAMESPACE::fputil::exact_mult(0x1.0p+1023, 0.0);
static_assert(CONSTEXPR_EXACT_MULT_ZERO_D.hi == 0.0);
static_assert(CONSTEXPR_EXACT_MULT_ZERO_D.lo == 0.0);

constexpr auto CONSTEXPR_EXACT_MULT_SCALE_F =
    LIBC_NAMESPACE::fputil::exact_mult(0x1.0p+120f, 0x1.0p-120f);
static_assert(CONSTEXPR_EXACT_MULT_SCALE_F.hi == 1.0f);
static_assert(CONSTEXPR_EXACT_MULT_SCALE_F.lo == 0.0f);

constexpr auto CONSTEXPR_EXACT_MULT_FULL_F =
    LIBC_NAMESPACE::fputil::exact_mult(0x1.fffffep+126f, 0x1.fffffep-126f);
static_assert(CONSTEXPR_EXACT_MULT_FULL_F.hi == 0x1.fffffcp+1f);
static_assert(CONSTEXPR_EXACT_MULT_FULL_F.lo == 0x1.0p-46f);
#endif // LIBC_HAS_CONSTANT_EVALUATION

// Return true iff |err| < 2^(-neg_exp) * |ref|.
bool abs_lt_scaled(const DF256 &err, const DF256 &ref, int neg_exp) {
  if (err.mantissa.is_zero())
    return true;
  int bound_exp = ref.exponent - neg_exp;
  if (err.exponent != bound_exp)
    return err.exponent < bound_exp;
  return err.mantissa < ref.mantissa;
}

template <typename T> DF256 pair_to_df(const NumberPair<T> &p) {
  return LIBC_NAMESPACE::fputil::quick_add(DF256(p.hi), DF256(p.lo));
}

template <typename T> T ulp_of(T x) {
  FPBits<T> bits(x);
  int exp = bits.get_exponent();
  return FPBits<T>::create_value(
             LIBC_NAMESPACE::Sign::POS,
             static_cast<typename FPBits<T>::StorageType>(
                 exp - FPBits<T>::FRACTION_LEN + FPBits<T>::EXP_BIAS),
             0)
      .get_val();
}

} // namespace

class LlvmLibcDoubleDoubleTest : public LIBC_NAMESPACE::testing::FEnvSafeTest {
};

TEST_F(LlvmLibcDoubleDoubleTest, ExactMultDirectedRounding) {
  if constexpr (LIBC_NAMESPACE::TargetCpuHasFma<double>::VALUE) {
    // Exact product: (1 + 2^-52)^2 = (1 + 2^-51) + 2^-104
    //                              = (1 + 3*2^-52) + (-2^-52 + 2^-104).
    auto check_square = [](RoundingMode mode, double expected_hi,
                           double expected_lo) {
      ForceRoundingMode r(mode);
      if (!r.success)
        return;
      double a = 1.0 + 0x1.0p-52;
      LIBC_DO_NOT_OPTIMIZE(a);
      DoubleDouble prod = LIBC_NAMESPACE::fputil::exact_mult(a, a);
      EXPECT_FP_EQ(prod.hi, expected_hi);
      EXPECT_FP_EQ(prod.lo, expected_lo);
    };

    check_square(RoundingMode::Nearest, 1.0 + 0x1.0p-51, 0x1.0p-104);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    check_square(RoundingMode::Upward, 1.0 + 0x1.8p-51,
                 -0x1.0p-52 + 0x1.0p-104);
    check_square(RoundingMode::Downward, 1.0 + 0x1.0p-51, 0x1.0p-104);
    check_square(RoundingMode::TowardZero, 1.0 + 0x1.0p-51, 0x1.0p-104);
#endif

    // Four-way exact_mult + exact_add<false> cancellation pattern (as in
    // sincos, b/586440175):
    //   p0 = (1 + 2^-52) * (1 + 2^-52)   =  1 + 2^-51 + 2^-104
    //   p1 = (1 + 2^-51) * -(1 + 2^-51)  = -1 - 2^-50 - 2^-102
    //   p0 + p1 = -(2^-51 + 1.5 * 2^-103) (exact midpoint in ulp(2^-51))
    //   p2 = (1 + 2^-50) * (1 + 2^-50)   =  1 + 2^-49 + 2^-100
    //   p3 = (1 + 2^-49) * -(1 + 2^-49)  = -1 - 2^-48 - 2^-98
    //   p2 + p3 = -(2^-49 + 3 * 2^-100)  (exact binary64:
    //   -0x1.0000000000006p-49)
    auto check_four_way = [](RoundingMode mode, double expected_s0,
                             double expected_s1) {
      ForceRoundingMode r(mode);
      if (!r.success)
        return;

      double a0 = 1.0 + 0x1.0p-52;
      double b0 = 1.0 + 0x1.0p-52;
      double a1 = 1.0 + 0x1.0p-51;
      double b1 = -(1.0 + 0x1.0p-51);
      double a2 = 1.0 + 0x1.0p-50;
      double b2 = 1.0 + 0x1.0p-50;
      double a3 = 1.0 + 0x1.0p-49;
      double b3 = -(1.0 + 0x1.0p-49);
      LIBC_DO_NOT_OPTIMIZE(a0, b0, a1, b1, a2, b2, a3, b3);

      DoubleDouble p0 = LIBC_NAMESPACE::fputil::exact_mult(a0, b0);
      DoubleDouble p1 = LIBC_NAMESPACE::fputil::exact_mult(a1, b1);
      DoubleDouble p2 = LIBC_NAMESPACE::fputil::exact_mult(a2, b2);
      DoubleDouble p3 = LIBC_NAMESPACE::fputil::exact_mult(a3, b3);

      DoubleDouble s0 = LIBC_NAMESPACE::fputil::exact_add<false>(p0.hi, p1.hi);
      DoubleDouble s1 = LIBC_NAMESPACE::fputil::exact_add<false>(p2.hi, p3.hi);
      s0.lo += p0.lo + p1.lo;
      s1.lo += p2.lo + p3.lo;

      EXPECT_FP_EQ(s0.hi + s0.lo, expected_s0);
      EXPECT_FP_EQ(s1.hi + s1.lo, expected_s1);
    };

    check_four_way(RoundingMode::Nearest, -0x1.0000000000002p-51,
                   -0x1.0000000000006p-49);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    check_four_way(RoundingMode::Upward, -0x1.0000000000001p-51,
                   -0x1.0000000000006p-49);
    check_four_way(RoundingMode::Downward, -0x1.0000000000002p-51,
                   -0x1.0000000000006p-49);
    check_four_way(RoundingMode::TowardZero, -0x1.0000000000001p-51,
                   -0x1.0000000000006p-49);
#endif
  }
}

TEST_F(LlvmLibcDoubleDoubleTest, MulDdAllRoundingModes) {
  constexpr RoundingMode MODES[] = {
      RoundingMode::Nearest,
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      RoundingMode::Upward,
      RoundingMode::Downward,
      RoundingMode::TowardZero,
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  };

  for (RoundingMode mode : MODES) {
    ForceRoundingMode r(mode);
    if (!r.success)
      continue;

    // Half-ULP boundary with 52-bit x 53-bit full-mantissa inputs (same-sign
    // and opposite-sign):
    //   (1 + 2^-51) * (2 - 2^-52) = (2 + 2^-51) + (2^-52 - 2^-103),
    // which is exact for mul_dd<true> for all rounding modes (FMA and non-FMA).
    double a = 1.0 + 0x1.0p-51;
    double b = 0x1.fffffffffffffp0;
    double neg_b = -b;
    LIBC_DO_NOT_OPTIMIZE(a, b, neg_b);
    DoubleDouble p = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(a, b);
    DoubleDouble err_hi =
        LIBC_NAMESPACE::fputil::exact_add(p.hi, -(2.0 + 0x1.0p-51));
    double residual = (err_hi.hi - 0x1.ffffffffffffcp-53) + err_hi.lo + p.lo;
    EXPECT_TRUE(residual == 0.0);

    DoubleDouble p_neg =
        LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(a, neg_b);
    DoubleDouble err_neg_hi =
        LIBC_NAMESPACE::fputil::exact_add(p_neg.hi, 2.0 + 0x1.0p-51);
    double residual_neg =
        (err_neg_hi.hi + 0x1.ffffffffffffcp-53) + err_neg_hi.lo + p_neg.lo;
    EXPECT_TRUE(residual_neg == 0.0);

    // Full 53-bit x 53-bit mantissas:
    //   (2 - 2^-52)^2 = (4 - 2^-50) + 2^-104.
    // Error is <= 2^-104 * |a * b| = 2^-102 for all rounding modes.
    DoubleDouble sq = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(b, b);
    DoubleDouble sq_diff =
        LIBC_NAMESPACE::fputil::exact_add(sq.hi, -(4.0 - 0x1.0p-50));
    double sq_err = (sq_diff.hi + sq_diff.lo + sq.lo) - 0x1.0p-104;
    EXPECT_TRUE(sq_err >= -0x1.0p-102 && sq_err <= 0x1.0p-102);

    // Fast mul_dd<false> on full-mantissa opposite-sign inputs:
    //   |(a * b) - (r.hi + r.lo)| <= 2^-75 * |a * b|.
    double c = -0x1.5555555555555p0;
    LIBC_DO_NOT_OPTIMIZE(c);
    DoubleDouble ref = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(b, c);
    DoubleDouble fast =
        LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/false>(b, c);
    DoubleDouble d_hi = LIBC_NAMESPACE::fputil::exact_add(fast.hi, -ref.hi);
    double fast_err = (d_hi.hi + d_hi.lo) + (fast.lo - ref.lo);
    EXPECT_TRUE(fast_err >= -0x1.0p-73 && fast_err <= 0x1.0p-73);

    // Single-precision mul_dd: exact for ACCURATE=true and <= 2^-33 * |a * b|
    // for ACCURATE=false on full 24-bit mantissas (same- and opposite-sign).
    float fa = 0x1.fffffep0f;
    float fb = -0x1.555556p0f;
    LIBC_DO_NOT_OPTIMIZE(fa, fb);

    auto fsq = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(fa, fa);
    double fsq_exact = static_cast<double>(fa) * static_cast<double>(fa);
    EXPECT_TRUE((static_cast<double>(fsq.hi) - fsq_exact) +
                    static_cast<double>(fsq.lo) ==
                0.0);

    auto fneg = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/true>(fa, fb);
    double fneg_exact = static_cast<double>(fa) * static_cast<double>(fb);
    EXPECT_TRUE((static_cast<double>(fneg.hi) - fneg_exact) +
                    static_cast<double>(fneg.lo) ==
                0.0);

    auto ffast = LIBC_NAMESPACE::fputil::mul_dd</*ACCURATE=*/false>(fa, fb);
    double ffast_err = (static_cast<double>(ffast.hi) - fneg_exact) +
                       static_cast<double>(ffast.lo);
    double ffast_bound = -fneg_exact * 0x1.0p-33;
    EXPECT_TRUE(ffast_err >= -ffast_bound && ffast_err <= ffast_bound);
  }
}

TEST_F(LlvmLibcDoubleDoubleTest, BitSplitAllRoundingModes) {
  auto check_split = [](auto x, auto split_fn, size_t n_bits) {
    using T = decltype(x);
    using Bits = FPBits<T>;
    using U = typename Bits::StorageType;
    const U lo_mask = (U(1) << n_bits) - U(1);

    auto run_mode = [&](RoundingMode mode) {
      ForceRoundingMode r(mode);
      if (!r.success)
        return;
      T val = x;
      LIBC_DO_NOT_OPTIMIZE(val);
      NumberPair<T> s = split_fn(val);
      if (val == T(0)) {
        EXPECT_TRUE(Bits(s.hi).is_zero());
        EXPECT_TRUE(Bits(s.lo).is_zero());
      } else {
        EXPECT_FP_EQ(s.hi + s.lo, val);
      }
      EXPECT_EQ(static_cast<U>(Bits(s.hi).uintval() & lo_mask), U(0));
      if (s.lo != T(0)) {
        EXPECT_EQ(Bits(s.lo).is_neg(), Bits(val).is_neg());
      }
    };

    run_mode(RoundingMode::Nearest);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    run_mode(RoundingMode::Upward);
    run_mode(RoundingMode::Downward);
    run_mode(RoundingMode::TowardZero);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  };

  constexpr float FLOAT_INPUTS[] = {
      0.0f,
      -0.0f,
      FPBits<float>::min_subnormal().get_val(),
      -FPBits<float>::max_subnormal().get_val(),
      0x1.000002p+0f,
      -0x1.000002p+0f,
      0x1.fffffep+0f,
      -0x1.fffffep+0f,
      0x1.abcdeep+0f,
      -0x1.abcdeep+0f,
      FPBits<float>::max_normal().get_val(),
      -FPBits<float>::max_normal().get_val(),
  };
  for (float x : FLOAT_INPUTS) {
    check_split(
        x, [](float v) { return LIBC_NAMESPACE::fputil::bit_split(v); }, 12);
    check_split(
        x,
        [](float v) { return LIBC_NAMESPACE::fputil::bit_split</*N=*/6>(v); },
        6);
  }

  constexpr double DOUBLE_INPUTS[] = {
      0.0,
      -0.0,
      FPBits<double>::min_subnormal().get_val(),
      -FPBits<double>::max_subnormal().get_val(),
      0x1.0000000000001p+0,
      -0x1.0000000000001p+0,
      0x1.fffffffffffffp+0,
      -0x1.fffffffffffffp+0,
      0x1.123456789abcdp+0,
      -0x1.123456789abcdp+0,
      FPBits<double>::max_normal().get_val(),
      -FPBits<double>::max_normal().get_val(),
  };
  for (double x : DOUBLE_INPUTS) {
    check_split(
        x, [](double v) { return LIBC_NAMESPACE::fputil::bit_split(v); }, 27);
    check_split(
        x,
        [](double v) { return LIBC_NAMESPACE::fputil::bit_split</*N=*/6>(v); },
        6);
    check_split(
        x,
        [](double v) { return LIBC_NAMESPACE::fputil::bit_split</*N=*/39>(v); },
        39);
  }
}

TEST_F(LlvmLibcDoubleDoubleTest, MulDdFloatExactAllRoundingModes) {
  constexpr float INPUTS[] = {
      0x1.000002p+0f, 0x1.000ffep+0f, 0x1.001ffep+0f,   0x1.7ffffep+0f,
      0x1.fffffep+0f, 0x1.555554p+0f, 0x1.fffffep+120f,
  };
  constexpr float SIGNS[] = {1.0f, -1.0f};
  auto run_mode = [&](RoundingMode mode) {
    ForceRoundingMode r(mode);
    if (!r.success)
      return;
    for (float a_mag : INPUTS) {
      for (float b_mag : INPUTS) {
        // Avoid overflow/underflow in a * b.
        if (a_mag > 0x1.0p+60f && b_mag > 0x1.0p+60f)
          continue;
        for (float sa : SIGNS) {
          for (float sb : SIGNS) {
            float a = sa * a_mag;
            float b = sb * b_mag;
            LIBC_DO_NOT_OPTIMIZE(a, b);
            FloatFloat p = LIBC_NAMESPACE::fputil::mul_dd(a, b);
            EXPECT_FP_EQ(static_cast<double>(p.hi) + static_cast<double>(p.lo),
                         static_cast<double>(a) * static_cast<double>(b));
          }
        }
      }
    }
  };

  run_mode(RoundingMode::Nearest);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  run_mode(RoundingMode::Upward);
  run_mode(RoundingMode::Downward);
  run_mode(RoundingMode::TowardZero);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

TEST_F(LlvmLibcDoubleDoubleTest, MulDdDoubleAllRoundingModes) {
  constexpr double INPUTS[] = {
      0x1.0000000000001p+0, 0x1.0000007ffffffp+0, 0x1.000000fffffffp+0,
      0x1.7ffffffffffffp+0, 0x1.fffffffffffffp+0, 0x1.5555555555555p+0,
  };
  constexpr double SIGNS[] = {1.0, -1.0};
  auto run_mode = [&](RoundingMode mode, int err_bits) {
    ForceRoundingMode r(mode);
    if (!r.success)
      return;
    for (double a_mag : INPUTS) {
      for (double b_mag : INPUTS) {
        for (double sa : SIGNS) {
          for (double sb : SIGNS) {
            double a = sa * a_mag;
            double b = sb * b_mag;
            LIBC_DO_NOT_OPTIMIZE(a, b);
            DoubleDouble p = LIBC_NAMESPACE::fputil::mul_dd(a, b);
            DF256 exact = LIBC_NAMESPACE::fputil::quick_mul(DF256(a), DF256(b));
            DF256 got = pair_to_df(p);
            DF256 err = LIBC_NAMESPACE::fputil::quick_sub(got, exact);
            EXPECT_TRUE(abs_lt_scaled(err, exact, err_bits));
          }
        }
      }
    }

    // Large / small pair where Veltkamp split(a) would overflow (|a| > 2^997):
    double big = 0x1.fffffffffffffp+1000;
    double small = 0x1.fffffffffffffp-1000;
    LIBC_DO_NOT_OPTIMIZE(big, small);
    DoubleDouble p = LIBC_NAMESPACE::fputil::mul_dd(big, small);
    DF256 exact = LIBC_NAMESPACE::fputil::quick_mul(DF256(big), DF256(small));
    DF256 err = LIBC_NAMESPACE::fputil::quick_sub(pair_to_df(p), exact);
    EXPECT_TRUE(abs_lt_scaled(err, exact, err_bits));

    // Verify DoubleDouble * DoubleDouble quick_mult overload:
    DoubleDouble dd_a{0x1.0p-55, 0x1.123456789abcdp+0};
    DoubleDouble dd_b{-0x1.0p-55, 0x1.fedcba9876543p+0};
    LIBC_DO_NOT_OPTIMIZE(dd_a.hi, dd_a.lo, dd_b.hi, dd_b.lo);
    DoubleDouble dd_p = LIBC_NAMESPACE::fputil::quick_mult(dd_a, dd_b);
    DF256 dd_exact =
        LIBC_NAMESPACE::fputil::quick_mul(pair_to_df(dd_a), pair_to_df(dd_b));
    DF256 dd_err =
        LIBC_NAMESPACE::fputil::quick_sub(pair_to_df(dd_p), dd_exact);
    EXPECT_TRUE(abs_lt_scaled(dd_err, dd_exact, 100));
  };

  run_mode(RoundingMode::Nearest, 103);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  run_mode(RoundingMode::Upward, 102);
  run_mode(RoundingMode::Downward, 102);
  run_mode(RoundingMode::TowardZero, 102);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

TEST_F(LlvmLibcDoubleDoubleTest, DivFloatAllRoundingModes) {
  constexpr float HI_VALS[] = {
      0x1.000002p+0f, 0x1.000ffep+0f, 0x1.001ffep+0f,   0x1.7ffffep+0f,
      0x1.555554p+0f, 0x1.fffffep+0f, 0x1.fffffep+120f,
  };
  constexpr float LO_SCALES[] = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f};

  auto check_case = [](float ah, float al, float bh, float bl, int acc_bits,
                       int fast_bits) {
    FloatFloat a{al, ah};
    FloatFloat b{bl, bh};
    LIBC_DO_NOT_OPTIMIZE(a.hi, a.lo, b.hi, b.lo);

    DF256 df_a = pair_to_df(a);
    DF256 df_b = pair_to_df(b);

    // Exact relative error |r - a/b| / |a/b| = |b * r - a| / |a|.
    FloatFloat r_acc = LIBC_NAMESPACE::fputil::div(a, b);
    DF256 res_acc = LIBC_NAMESPACE::fputil::quick_sub(
        LIBC_NAMESPACE::fputil::quick_mul(df_b, pair_to_df(r_acc)), df_a);
    EXPECT_TRUE(abs_lt_scaled(res_acc, df_a, acc_bits));

    FloatFloat r_fast = LIBC_NAMESPACE::fputil::div</*ACCURATE=*/false>(a, b);
    DF256 res_fast = LIBC_NAMESPACE::fputil::quick_sub(
        LIBC_NAMESPACE::fputil::quick_mul(df_b, pair_to_df(r_fast)), df_a);
    EXPECT_TRUE(abs_lt_scaled(res_fast, df_a, fast_bits));

    if (al == 0.0f) {
      float a_scalar = ah;
      LIBC_DO_NOT_OPTIMIZE(a_scalar);
      FloatFloat rs_acc = LIBC_NAMESPACE::fputil::div(a_scalar, b);
      DF256 ress_acc = LIBC_NAMESPACE::fputil::quick_sub(
          LIBC_NAMESPACE::fputil::quick_mul(df_b, pair_to_df(rs_acc)), df_a);
      EXPECT_TRUE(abs_lt_scaled(ress_acc, df_a, acc_bits));

      FloatFloat rs_fast =
          LIBC_NAMESPACE::fputil::div</*ACCURATE=*/false>(a_scalar, b);
      DF256 ress_fast = LIBC_NAMESPACE::fputil::quick_sub(
          LIBC_NAMESPACE::fputil::quick_mul(df_b, pair_to_df(rs_fast)), df_a);
      EXPECT_TRUE(abs_lt_scaled(ress_fast, df_a, fast_bits));
    }
  };

  constexpr float SIGNS[] = {1.0f, -1.0f};
  auto run_mode = [&](RoundingMode mode, int acc_bits, int fast_bits) {
    ForceRoundingMode r(mode);
    if (!r.success)
      return;
    for (float a_mag : HI_VALS) {
      for (float b_mag : HI_VALS) {
        // Keep quotient normal and avoid extreme exponent ratios.
        if ((a_mag > 0x1.0p+60f) != (b_mag > 0x1.0p+60f))
          continue;
        float ua = ulp_of(a_mag);
        float ub = ulp_of(b_mag);
        for (float sa : SIGNS) {
          for (float sb : SIGNS) {
            for (float la : LO_SCALES) {
              for (float lb : LO_SCALES) {
                check_case(sa * a_mag, la * ua, sb * b_mag, lb * ub, acc_bits,
                           fast_bits);
              }
            }
          }
        }
      }
    }

    // Zero numerator:
    FloatFloat z_acc =
        LIBC_NAMESPACE::fputil::div(0.0f, FloatFloat{0x1.0p-25f, 1.5f});
    EXPECT_TRUE(FPBits<float>(z_acc.hi + z_acc.lo).is_zero());
    FloatFloat z_fast = LIBC_NAMESPACE::fputil::div</*ACCURATE=*/false>(
        -0.0f, FloatFloat{0x1.0p-25f, 1.5f});
    EXPECT_TRUE(FPBits<float>(z_fast.hi + z_fast.lo).is_zero());
  };

  run_mode(RoundingMode::Nearest, 42, 42);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  constexpr int DIRECTED_FAST_BITS =
      LIBC_NAMESPACE::TargetCpuHasFma<float>::VALUE ? 41 : 34;
  run_mode(RoundingMode::Upward, 41, DIRECTED_FAST_BITS);
  run_mode(RoundingMode::Downward, 41, DIRECTED_FAST_BITS);
  run_mode(RoundingMode::TowardZero, 41, DIRECTED_FAST_BITS);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}

TEST_F(LlvmLibcDoubleDoubleTest, DivDoubleAllRoundingModes) {
  constexpr double HI_VALS[] = {
      0x1.0000000000001p+0,    0x1.0000007ffffffp+0, 0x1.000000fffffffp+0,
      0x1.7ffffffffffffp+0,    0x1.fffffffffffffp+0, 0x1.ffffffffffffep+0,
      0x1.fffffffffffffp+1000,
  };
  constexpr double LO_SCALES[] = {0.0, 0.5, -0.5, 1.0, -1.0};

  auto check_case = [](double ah, double al, double bh, double bl, int acc_bits,
                       int fast_bits) {
    DoubleDouble a{al, ah};
    DoubleDouble b{bl, bh};
    LIBC_DO_NOT_OPTIMIZE(a.hi, a.lo, b.hi, b.lo);

    DF256 df_a = pair_to_df(a);
    DF256 df_b = pair_to_df(b);

    DoubleDouble r_acc = LIBC_NAMESPACE::fputil::div(a, b);
    DF256 res_acc = LIBC_NAMESPACE::fputil::quick_sub(
        LIBC_NAMESPACE::fputil::quick_mul(df_b, pair_to_df(r_acc)), df_a);
    EXPECT_TRUE(abs_lt_scaled(res_acc, df_a, acc_bits));

    DoubleDouble r_fast = LIBC_NAMESPACE::fputil::div</*ACCURATE=*/false>(a, b);
    DF256 res_fast = LIBC_NAMESPACE::fputil::quick_sub(
        LIBC_NAMESPACE::fputil::quick_mul(df_b, pair_to_df(r_fast)), df_a);
    EXPECT_TRUE(abs_lt_scaled(res_fast, df_a, fast_bits));

    if (al == 0.0) {
      double a_scalar = ah;
      LIBC_DO_NOT_OPTIMIZE(a_scalar);
      DoubleDouble rs_acc = LIBC_NAMESPACE::fputil::div(a_scalar, b);
      DF256 ress_acc = LIBC_NAMESPACE::fputil::quick_sub(
          LIBC_NAMESPACE::fputil::quick_mul(df_b, pair_to_df(rs_acc)), df_a);
      EXPECT_TRUE(abs_lt_scaled(ress_acc, df_a, acc_bits));

      DoubleDouble rs_fast =
          LIBC_NAMESPACE::fputil::div</*ACCURATE=*/false>(a_scalar, b);
      DF256 ress_fast = LIBC_NAMESPACE::fputil::quick_sub(
          LIBC_NAMESPACE::fputil::quick_mul(df_b, pair_to_df(rs_fast)), df_a);
      EXPECT_TRUE(abs_lt_scaled(ress_fast, df_a, fast_bits));
    }
  };

  constexpr double SIGNS[] = {1.0, -1.0};
  auto run_mode = [&](RoundingMode mode, int acc_bits, int fast_bits) {
    ForceRoundingMode r(mode);
    if (!r.success)
      return;
    for (double a_mag : HI_VALS) {
      for (double b_mag : HI_VALS) {
        if ((a_mag > 0x1.0p+500) != (b_mag > 0x1.0p+500))
          continue;
        double ua = ulp_of(a_mag);
        double ub = ulp_of(b_mag);
        for (double sa : SIGNS) {
          for (double sb : SIGNS) {
            for (double la : LO_SCALES) {
              for (double lb : LO_SCALES) {
                check_case(sa * a_mag, la * ua, sb * b_mag, lb * ub, acc_bits,
                           fast_bits);
              }
            }
          }
        }
      }
    }

    // Adversarial case where a ~ b * r with both b and r near 2 - eps and
    // all-1s low 27 bits (stresses e2 = e1 - p_hl in non-FMA ACCURATE=false):
    double bh = 0x1.fffffffffffffp+0;
    double a0 = bh * bh;
    for (int delta = -2; delta <= 2; ++delta) {
      double ah =
          FPBits<double>(FPBits<double>(a0).uintval() + delta).get_val();
      check_case(ah, 0.0, bh, 0.0, acc_bits, fast_bits);
      check_case(-ah, 0.0, bh, 0.0, acc_bits, fast_bits);
    }

    // Zero numerator:
    DoubleDouble z_acc =
        LIBC_NAMESPACE::fputil::div(0.0, DoubleDouble{0x1.0p-55, 1.5});
    EXPECT_TRUE(FPBits<double>(z_acc.hi + z_acc.lo).is_zero());
    DoubleDouble z_fast = LIBC_NAMESPACE::fputil::div</*ACCURATE=*/false>(
        -0.0, DoubleDouble{0x1.0p-55, 1.5});
    EXPECT_TRUE(FPBits<double>(z_fast.hi + z_fast.lo).is_zero());
  };

  run_mode(RoundingMode::Nearest, 100, 100);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  constexpr int DIRECTED_FAST_BITS =
      LIBC_NAMESPACE::TargetCpuHasFma<double>::VALUE ? 99 : 77;
  run_mode(RoundingMode::Upward, 99, DIRECTED_FAST_BITS);
  run_mode(RoundingMode::Downward, 99, DIRECTED_FAST_BITS);
  run_mode(RoundingMode::TowardZero, 99, DIRECTED_FAST_BITS);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
}
