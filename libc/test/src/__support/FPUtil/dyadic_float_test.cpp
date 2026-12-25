//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for the DyadicFloat class and subnormal underflow boundary
/// rounding.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/__support/FPUtil/dyadic_float.h"
#include "src/__support/FPUtil/float16.h"
#include "src/__support/big_int.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/sign.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/RoundingModeUtils.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

using DFloat128 = LIBC_NAMESPACE::fputil::DyadicFloat<128>;
using Float192 = LIBC_NAMESPACE::fputil::DyadicFloat<192>;
using Float256 = LIBC_NAMESPACE::fputil::DyadicFloat<256>;
using LIBC_NAMESPACE::Sign;
using LIBC_NAMESPACE::fputil::BFloat16;
using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
using LIBC_NAMESPACE::fputil::testing::RoundingMode;

TEST(LlvmLibcDyadicFloatTest, BasicConversions) {
  DFloat128 x(Sign::POS, /*exponent*/ 0,
              /*mantissa*/ DFloat128::MantissaType(1));
  ASSERT_FP_EQ(1.0f, float(x));
  ASSERT_FP_EQ(1.0, double(x));

  DFloat128 y(0x1.0p-53);
  ASSERT_FP_EQ(0x1.0p-53f, float(y));
  ASSERT_FP_EQ(0x1.0p-53, double(y));

  DFloat128 z = quick_add(x, y);

  EXPECT_FP_EQ_ALL_ROUNDING(float(x) + float(y), float(z));
  EXPECT_FP_EQ_ALL_ROUNDING(double(x) + double(y), double(z));
}

TEST(LlvmLibcDyadicFloatTest, QuickAdd) {
  Float192 x(Sign::POS, /*exponent*/ 0,
             /*mantissa*/ Float192::MantissaType(0x123456));
  ASSERT_FP_EQ(0x1.23456p20, double(x));

  Float192 y(0x1.abcdefp-20);
  ASSERT_FP_EQ(0x1.abcdefp-20, double(y));

  Float192 z = quick_add(x, y);
  EXPECT_FP_EQ_ALL_ROUNDING(double(x) + double(y), double(z));

  DFloat128 a(0x1.0p0);
  ASSERT_FP_EQ(0x1.0p0, double(a));

  DFloat128 b(0x1.0p128);
  ASSERT_FP_EQ(0x1.0p128, double(b));

  DFloat128 c1 = quick_add(a, b);
  EXPECT_FP_EQ(double(a) + double(b), double(c1));

  DFloat128 c2 = quick_add(b, a);
  EXPECT_FP_EQ(double(b) + double(a), double(c2));
}

TEST(LlvmLibcDyadicFloatTest, QuickMul) {
  Float256 x(Sign::POS, /*exponent*/ 0,
             /*mantissa*/ Float256::MantissaType(0x123456));
  ASSERT_FP_EQ(0x1.23456p20, double(x));

  Float256 y(0x1.abcdefp-25);
  ASSERT_FP_EQ(0x1.abcdefp-25, double(y));

  Float256 z = quick_mul(x, y);
  EXPECT_FP_EQ_ALL_ROUNDING(double(x) * double(y), double(z));
}

#define TEST_EDGE_RANGES(Name, Type)                                           \
  TEST(LlvmLibcDyadicFloatTest, EdgeRanges##Name) {                            \
    using Bits = LIBC_NAMESPACE::fputil::FPBits<Type>;                         \
    using DFType = LIBC_NAMESPACE::fputil::DyadicFloat<Bits::STORAGE_LEN>;     \
    Type max_normal = Bits::max_normal().get_val();                            \
    Type min_normal = Bits::min_normal().get_val();                            \
    Type min_subnormal = Bits::min_subnormal().get_val();                      \
    Type two(2);                                                               \
                                                                               \
    DFType x(min_normal);                                                      \
    EXPECT_FP_EQ_ALL_ROUNDING(min_normal, static_cast<Type>(x));               \
    --x.exponent;                                                              \
    EXPECT_FP_EQ(min_normal / two, static_cast<Type>(x));                      \
                                                                               \
    DFType y(two * min_normal - min_subnormal);                                \
    --y.exponent;                                                              \
    EXPECT_FP_EQ(min_normal, static_cast<Type>(y));                            \
                                                                               \
    DFType z(min_subnormal);                                                   \
    EXPECT_FP_EQ_ALL_ROUNDING(min_subnormal, static_cast<Type>(z));            \
    --z.exponent;                                                              \
    EXPECT_FP_EQ(Bits::zero().get_val(), static_cast<Type>(z));                \
                                                                               \
    DFType t(max_normal);                                                      \
    EXPECT_FP_EQ_ALL_ROUNDING(max_normal, static_cast<Type>(t));               \
    ++t.exponent;                                                              \
    EXPECT_FP_EQ(Bits::inf().get_val(), static_cast<Type>(t));                 \
  }                                                                            \
  static_assert(true, "Require semicolon.")

TEST_EDGE_RANGES(Float, float);
TEST_EDGE_RANGES(Double, double);
TEST_EDGE_RANGES(LongDouble, long double);
#ifdef LIBC_TYPES_HAS_FLOAT16
TEST_EDGE_RANGES(Float16, float16);
#endif
TEST_EDGE_RANGES(SoftFloat16, LIBC_NAMESPACE::fputil::Float16);

template <typename T> void check_generic_as_exceptions() {
  using Bits = LIBC_NAMESPACE::fputil::FPBits<T>;
  using StorageType = typename Bits::StorageType;
  using DFType = LIBC_NAMESPACE::fputil::DyadicFloat<64>;

  auto convert = [](const DFType &x) {
    return x.template generic_as<T, /*ShouldSignalExceptions=*/true>();
  };

  // Exact conversions, including signed boundaries and subnormals, must not
  // raise FE_INEXACT or FE_UNDERFLOW in any rounding mode.
  const T exact_values[] = {
      Bits::zero(Sign::POS).get_val(),
      Bits::zero(Sign::NEG).get_val(),
      Bits::one(Sign::POS).get_val(),
      Bits::one(Sign::NEG).get_val(),
      Bits::min_normal(Sign::POS).get_val(),
      Bits::min_normal(Sign::NEG).get_val(),
      Bits::min_subnormal(Sign::POS).get_val(),
      Bits::min_subnormal(Sign::NEG).get_val(),
      Bits::max_subnormal(Sign::POS).get_val(),
      Bits::max_subnormal(Sign::NEG).get_val(),
      Bits::max_normal(Sign::POS).get_val(),
      Bits::max_normal(Sign::NEG).get_val(),
  };

  for (T val : exact_values) {
    DFType x(val);
    EXPECT_FP_EQ_WITH_EXCEPTION_ALL_ROUNDING(val, convert(x), 0);
  }

  T one = Bits::one(Sign::POS).get_val();
  T one_plus_ulp =
      Bits(static_cast<StorageType>(Bits::one(Sign::POS).uintval() + 1))
          .get_val();
  T one_plus_2ulp =
      Bits(static_cast<StorageType>(Bits::one(Sign::POS).uintval() + 2))
          .get_val();
  T neg_one = Bits::one(Sign::NEG).get_val();
  T neg_one_plus_ulp =
      Bits(static_cast<StorageType>(Bits::one(Sign::NEG).uintval() + 1))
          .get_val();

  // Positive inexact (+1 + 0.25 ULP: round = false, sticky = true).
  DFType pos_quarter_ulp = LIBC_NAMESPACE::fputil::quick_add(
      DFType(one),
      DFType(Sign::POS, -(Bits::FRACTION_LEN + 2), DFType::MantissaType(1)));
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(one, convert(pos_quarter_ulp),
                                               FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(
      one_plus_ulp, convert(pos_quarter_ulp), FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(one, convert(pos_quarter_ulp),
                                                FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_TOWARD_ZERO(
      one, convert(pos_quarter_ulp), FE_INEXACT);

  // Negative inexact (-1 - 0.25 ULP: exercises FE_DOWNWARD increment).
  DFType neg_quarter_ulp = -pos_quarter_ulp;
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(
      neg_one, convert(neg_quarter_ulp), FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(neg_one, convert(neg_quarter_ulp),
                                              FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
      neg_one_plus_ulp, convert(neg_quarter_ulp), FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_TOWARD_ZERO(
      neg_one, convert(neg_quarter_ulp), FE_INEXACT);

  // Midpoint ties (+0.5 ULP: round = true, sticky = false).
  // Even LSB (1.0 + 0.5 ULP): tie-to-even stays at 1.0.
  DFType half_ulp(Sign::POS, -(Bits::FRACTION_LEN + 1),
                  DFType::MantissaType(1));
  DFType tie_even = LIBC_NAMESPACE::fputil::quick_add(DFType(one), half_ulp);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(one, convert(tie_even),
                                               FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(one_plus_ulp, convert(tie_even),
                                              FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(one, convert(tie_even),
                                                FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_TOWARD_ZERO(one, convert(tie_even),
                                                   FE_INEXACT);

  // Odd LSB ((1.0 + 1 ULP) + 0.5 ULP): tie-to-even rounds up to 1.0 + 2 ULP.
  DFType tie_odd =
      LIBC_NAMESPACE::fputil::quick_add(DFType(one_plus_ulp), half_ulp);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(one_plus_2ulp, convert(tie_odd),
                                               FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(one_plus_2ulp, convert(tie_odd),
                                              FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(one_plus_ulp, convert(tie_odd),
                                                FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_TOWARD_ZERO(
      one_plus_ulp, convert(tie_odd), FE_INEXACT);

  // Inexact subnormal underflow: 0.5 * min_subnormal (round = true,
  // sticky = false) and 0.25 * min_subnormal (round = false, sticky = true).
  T zero = Bits::zero(Sign::POS).get_val();
  T min_subnormal = Bits::min_subnormal(Sign::POS).get_val();
  DFType half_min_subnormal(min_subnormal);
  --half_min_subnormal.exponent;
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(
      zero, convert(half_min_subnormal), FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(
      min_subnormal, convert(half_min_subnormal), FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
      zero, convert(half_min_subnormal), FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_TOWARD_ZERO(
      zero, convert(half_min_subnormal), FE_UNDERFLOW | FE_INEXACT);

  DFType quarter_min_subnormal = half_min_subnormal;
  --quarter_min_subnormal.exponent;
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(
      zero, convert(quarter_min_subnormal), FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(
      min_subnormal, convert(quarter_min_subnormal), FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
      zero, convert(quarter_min_subnormal), FE_UNDERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_TOWARD_ZERO(
      zero, convert(quarter_min_subnormal), FE_UNDERFLOW | FE_INEXACT);

  // Rounding into overflow (max_normal + 0.5 ULP): rounds to inf with
  // FE_OVERFLOW | FE_INEXACT in FE_TONEAREST/FE_UPWARD, stays max_normal with
  // FE_INEXACT only in FE_DOWNWARD/FE_TOWARDZERO.
  T max_normal = Bits::max_normal(Sign::POS).get_val();
  T inf = Bits::inf(Sign::POS).get_val();
  DFType max_plus_half_ulp = LIBC_NAMESPACE::fputil::quick_add(
      DFType(max_normal),
      DFType(Sign::POS, Bits::EXP_BIAS - Bits::FRACTION_LEN - 1,
             DFType::MantissaType(1)));
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_NEAREST(inf, convert(max_plus_half_ulp),
                                               FE_OVERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_UPWARD(inf, convert(max_plus_half_ulp),
                                              FE_OVERFLOW | FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_DOWNWARD(
      max_normal, convert(max_plus_half_ulp), FE_INEXACT);
  EXPECT_FP_EQ_WITH_EXCEPTION_ROUNDING_TOWARD_ZERO(
      max_normal, convert(max_plus_half_ulp), FE_INEXACT);
}

TEST(LlvmLibcDyadicFloatTest, GenericAsExactDoesNotRaiseInexact) {
  check_generic_as_exceptions<float>();
  check_generic_as_exceptions<double>();
#ifdef LIBC_TYPES_HAS_FLOAT16
  check_generic_as_exceptions<float16>();
#endif
}

TEST(LlvmLibcDyadicFloatTest, RoundingDirectionDirectedLargeRShift) {
  using LIBC_NAMESPACE::UInt;
  using LIBC_NAMESPACE::fputil::rounding_direction;
  using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
  using LIBC_NAMESPACE::fputil::testing::RoundingMode;

  const UInt<128> tiny = UInt<128>(1) << 127;
  const UInt<128> minus_one = ~UInt<128>(0);

  // Under FE_UPWARD, any positive nonzero value with rshift >= Bits rounds up
  // to +1, while negative values round toward 0 (-1 direction).
  {
    ForceRoundingMode r(RoundingMode::Upward);
    if (r.success) {
      EXPECT_EQ(rounding_direction(UInt<128>(0), 128, Sign::POS), 0);
      EXPECT_EQ(rounding_direction(UInt<128>(0), 200, Sign::NEG), 0);
      EXPECT_EQ(rounding_direction(tiny, 128, Sign::POS), 1);
      EXPECT_EQ(rounding_direction(tiny, 200, Sign::POS), 1);
      EXPECT_EQ(rounding_direction(tiny, 128, Sign::NEG), -1);
      EXPECT_EQ(rounding_direction(tiny, 200, Sign::NEG), -1);

      int round_dir = 0;
      DFloat128 pos_eq(Sign::POS, -128, tiny);
      EXPECT_EQ(pos_eq.as_mantissa_type_rounded(&round_dir), UInt<128>(1));
      EXPECT_EQ(round_dir, 1);

      DFloat128 pos_gt(Sign::POS, -200, tiny);
      EXPECT_EQ(pos_gt.as_mantissa_type_rounded(&round_dir), UInt<128>(1));
      EXPECT_EQ(round_dir, 1);

      DFloat128 neg_gt(Sign::NEG, -200, tiny);
      EXPECT_EQ(neg_gt.as_mantissa_type_rounded(&round_dir), UInt<128>(0));
      EXPECT_EQ(round_dir, -1);
    }
  }

  // Under FE_DOWNWARD, any negative nonzero value with rshift >= Bits rounds
  // away from 0 to -1, while positive values round toward 0 (-1 direction).
  {
    ForceRoundingMode r(RoundingMode::Downward);
    if (r.success) {
      EXPECT_EQ(rounding_direction(UInt<128>(0), 128, Sign::NEG), 0);
      EXPECT_EQ(rounding_direction(UInt<128>(0), 200, Sign::POS), 0);
      EXPECT_EQ(rounding_direction(tiny, 128, Sign::NEG), 1);
      EXPECT_EQ(rounding_direction(tiny, 200, Sign::NEG), 1);
      EXPECT_EQ(rounding_direction(tiny, 128, Sign::POS), -1);
      EXPECT_EQ(rounding_direction(tiny, 200, Sign::POS), -1);

      int round_dir = 0;
      DFloat128 neg_eq(Sign::NEG, -128, tiny);
      EXPECT_EQ(neg_eq.as_mantissa_type_rounded(&round_dir), minus_one);
      EXPECT_EQ(round_dir, 1);

      DFloat128 neg_gt(Sign::NEG, -200, tiny);
      EXPECT_EQ(neg_gt.as_mantissa_type_rounded(&round_dir), minus_one);
      EXPECT_EQ(round_dir, 1);

      DFloat128 pos_gt(Sign::POS, -200, tiny);
      EXPECT_EQ(pos_gt.as_mantissa_type_rounded(&round_dir), UInt<128>(0));
      EXPECT_EQ(round_dir, -1);
    }
  }

  // Under FE_TOWARDZERO, all nonzero values with rshift >= Bits truncate to 0.
  {
    ForceRoundingMode r(RoundingMode::TowardZero);
    if (r.success) {
      EXPECT_EQ(rounding_direction(tiny, 128, Sign::POS), -1);
      EXPECT_EQ(rounding_direction(tiny, 200, Sign::NEG), -1);
    }
  }
}

TEST(LlvmLibcDyadicFloatTest, UnderflowBoundaryMacroConsistency) {
  static_assert(LIBC_MATH_UNDERFLOW_BOUNDARY ==
                    LIBC_MATH_UNDERFLOW_BOUNDARY_BEFORE_ROUNDING ||
                LIBC_MATH_UNDERFLOW_BOUNDARY ==
                    LIBC_MATH_UNDERFLOW_BOUNDARY_AFTER_ROUNDING);
  EXPECT_EQ(LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING,
            (LIBC_MATH_UNDERFLOW_BOUNDARY ==
             LIBC_MATH_UNDERFLOW_BOUNDARY_AFTER_ROUNDING));
}

template <typename T, size_t Bits>
class DyadicFloatUnderflowBoundaryTest
    : public LIBC_NAMESPACE::testing::FEnvSafeTest {
  using BitsT = LIBC_NAMESPACE::fputil::FPBits<T>;
  using DFType = LIBC_NAMESPACE::fputil::DyadicFloat<Bits>;
  using MantT = typename DFType::MantissaType;

  static constexpr int E_MIN = 1 - BitsT::EXP_BIAS;
  static constexpr int P = BitsT::FRACTION_LEN + 1;

  template <bool AfterRounding>
  void check_convert(RoundingMode mode, const DFType &val, T expected,
                     int expected_except, int expected_errno,
                     bool check_default) {
    ForceRoundingMode r(mode);
    if (!r.success)
      return;

    DFType input = val;
    volatile int runtime_exp = input.exponent;
    input.exponent = runtime_exp;

    constexpr int IEEE_EXCEPT =
        FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;

    auto verify_conversion = [&](auto &&convert) {
      libc_errno = 0;
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      T actual = convert();
      int actual_except = LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT);
      int actual_errno = libc_errno;
      EXPECT_FP_EQ(expected, actual);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      if (math_errhandling & MATH_ERREXCEPT) {
        EXPECT_EQ(actual_except, expected_except);
      }
#else
      (void)actual_except;
      (void)expected_except;
#endif // LIBC_MATH_HAS_NO_EXCEPT
#ifndef LIBC_MATH_HAS_NO_ERRNO
      if (math_errhandling & MATH_ERRNO) {
        EXPECT_EQ(actual_errno, expected_errno);
      }
#else
      (void)actual_errno;
      (void)expected_errno;
#endif // LIBC_MATH_HAS_NO_ERRNO
    };

    verify_conversion([&]() {
      return input.template as<T, /*ShouldSignalExceptions=*/true,
                               /*UnderflowAfterRounding=*/AfterRounding>();
    });
    verify_conversion([&]() {
      return input
          .template generic_as<T, /*ShouldSignalExceptions=*/true,
                               /*UnderflowAfterRounding=*/AfterRounding>();
    });

    if (check_default &&
        AfterRounding == LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING) {
      verify_conversion([&]() { return static_cast<T>(input); });
    }
  }

  template <bool AfterRounding> void run_sign(Sign sign) {
    T max_sub = BitsT::max_subnormal(sign).get_val();
    T min_norm = BitsT::min_normal(sign).get_val();
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    T away_val = min_norm;
    T toward_val = max_sub;
    T up_val = sign.is_pos() ? away_val : toward_val;
    T down_val = sign.is_neg() ? away_val : toward_val;
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

    constexpr int UF_EX = FE_UNDERFLOW | FE_INEXACT;
    constexpr int INEX = FE_INEXACT;

    // 1) Exact max_subnormal = 2^E_min - 2^(E_min - P + 1): exact in all modes.
    MantT max_sub_m = (MantT(1) << (P - 1)) - MantT(1);
    DFType exact_max_sub(sign, E_MIN - P + 1, max_sub_m);
    check_convert<AfterRounding>(RoundingMode::Nearest, exact_max_sub, max_sub,
                                 0, 0, true);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    check_convert<AfterRounding>(RoundingMode::Upward, exact_max_sub, max_sub,
                                 0, 0, true);
    check_convert<AfterRounding>(RoundingMode::Downward, exact_max_sub, max_sub,
                                 0, 0, true);
    check_convert<AfterRounding>(RoundingMode::TowardZero, exact_max_sub,
                                 max_sub, 0, 0, true);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

    // 2) 2^E_min - 2^(E_min - P + 1) + 2^(E_min - P - 2) (b0 = 0, r = 0, s =
    // 1): Away-from-zero rounds to min_normal, yet |R_{P,inf}(v)| < 2^E_min, so
    // BOTH before-rounding and after-rounding must signal FE_UNDERFLOW.
    DFType below_half_ulp(sign, E_MIN - P - 2, (max_sub_m << 3) | MantT(1));
    check_convert<AfterRounding>(RoundingMode::Nearest, below_half_ulp, max_sub,
                                 UF_EX, ERANGE, true);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    check_convert<AfterRounding>(RoundingMode::Upward, below_half_ulp, up_val,
                                 UF_EX, ERANGE, true);
    check_convert<AfterRounding>(RoundingMode::Downward, below_half_ulp,
                                 down_val, UF_EX, ERANGE, true);
    check_convert<AfterRounding>(RoundingMode::TowardZero, below_half_ulp,
                                 toward_val, UF_EX, ERANGE, true);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

    // 3) Exact subnormal midpoint 2^E_min - 2^(E_min - P) (b0 = 1, r = 0, s =
    // 0): Ties to even min_normal in FE_TONEAREST, yet |R_{P,inf}(v)| <
    // 2^E_min, so BOTH before-rounding and after-rounding must signal
    // FE_UNDERFLOW.
    DFType exact_mid(sign, E_MIN - P, (max_sub_m << 1) | MantT(1));
    check_convert<AfterRounding>(RoundingMode::Nearest, exact_mid, min_norm,
                                 UF_EX, ERANGE, true);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    check_convert<AfterRounding>(RoundingMode::Upward, exact_mid, up_val, UF_EX,
                                 ERANGE, true);
    check_convert<AfterRounding>(RoundingMode::Downward, exact_mid, down_val,
                                 UF_EX, ERANGE, true);
    check_convert<AfterRounding>(RoundingMode::TowardZero, exact_mid,
                                 toward_val, UF_EX, ERANGE, true);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

    // 4) 2^E_min - 2^(E_min - P) + 2^(E_min - P - 2) (b0 = 1, r = 0, s = 1):
    // In FE_TONEAREST, |R_{P,inf}(v)| < 2^E_min -> underflows in BOTH modes.
    // Away from zero, |R_{P,inf}(v)| == 2^E_min -> underflows only in
    // before-rounding mode.
    DFType above_mid(sign, E_MIN - P - 2, (max_sub_m << 3) | MantT(5));
    check_convert<AfterRounding>(RoundingMode::Nearest, above_mid, min_norm,
                                 UF_EX, ERANGE, true);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    int away_ex = AfterRounding ? INEX : UF_EX;
    int away_err = AfterRounding ? 0 : ERANGE;
    check_convert<AfterRounding>(RoundingMode::Upward, above_mid, up_val,
                                 sign.is_pos() ? away_ex : UF_EX,
                                 sign.is_pos() ? away_err : ERANGE, true);
    check_convert<AfterRounding>(RoundingMode::Downward, above_mid, down_val,
                                 sign.is_neg() ? away_ex : UF_EX,
                                 sign.is_neg() ? away_err : ERANGE, true);
    check_convert<AfterRounding>(RoundingMode::TowardZero, above_mid,
                                 toward_val, UF_EX, ERANGE, true);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

    // 5) Exact P-bit tie 2^E_min - 2^(E_min - P - 1) (b0 = 1, r = 1, s = 0)
    // and interior 2^E_min - 2^(E_min - P - 2) (b0 = 1, r = 1, s = 1):
    // In FE_TONEAREST and away-from-zero, |R_{P,inf}(v)| == 2^E_min ->
    // underflows only in before-rounding mode.
    DFType p_bit_tie(sign, E_MIN - P - 1, (max_sub_m << 2) | MantT(3));
    DFType near_min_norm(sign, E_MIN - P - 2, (max_sub_m << 3) | MantT(7));
    int rn_ex = AfterRounding ? INEX : UF_EX;
    int rn_err = AfterRounding ? 0 : ERANGE;
    const DFType cases[2] = {p_bit_tie, near_min_norm};
    for (const DFType &tc : cases) {
      check_convert<AfterRounding>(RoundingMode::Nearest, tc, min_norm, rn_ex,
                                   rn_err, true);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      check_convert<AfterRounding>(RoundingMode::Upward, tc, up_val,
                                   sign.is_pos() ? rn_ex : UF_EX,
                                   sign.is_pos() ? rn_err : ERANGE, true);
      check_convert<AfterRounding>(RoundingMode::Downward, tc, down_val,
                                   sign.is_neg() ? rn_ex : UF_EX,
                                   sign.is_neg() ? rn_err : ERANGE, true);
      check_convert<AfterRounding>(RoundingMode::TowardZero, tc, toward_val,
                                   UF_EX, ERANGE, true);
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    }
  }

public:
  void test_underflow_boundaries() {
    run_sign</*AfterRounding=*/false>(Sign::POS);
    run_sign</*AfterRounding=*/false>(Sign::NEG);
    run_sign</*AfterRounding=*/true>(Sign::POS);
    run_sign</*AfterRounding=*/true>(Sign::NEG);
  }
};

#define TEST_UNDERFLOW_BOUNDARIES(Name, Type, Bits)                            \
  using LlvmLibcDyadicFloatUnderflow##Name =                                   \
      DyadicFloatUnderflowBoundaryTest<Type, Bits>;                            \
  TEST_F(LlvmLibcDyadicFloatUnderflow##Name, SubnormalUnderflowBoundary) {     \
    test_underflow_boundaries();                                               \
  }                                                                            \
  static_assert(true, "Require semicolon.")

TEST_UNDERFLOW_BOUNDARIES(Float, float, 128);
TEST_UNDERFLOW_BOUNDARIES(Double, double, 128);
TEST_UNDERFLOW_BOUNDARIES(LongDouble, long double, 192);
TEST_UNDERFLOW_BOUNDARIES(BFloat16, bfloat16, 64);
#ifdef LIBC_TYPES_HAS_FLOAT16
TEST_UNDERFLOW_BOUNDARIES(Float16, float16, 64);
#endif // LIBC_TYPES_HAS_FLOAT16
#ifdef LIBC_TYPES_HAS_FLOAT128
TEST_UNDERFLOW_BOUNDARIES(Float128, float128, 256);
#endif // LIBC_TYPES_HAS_FLOAT128
