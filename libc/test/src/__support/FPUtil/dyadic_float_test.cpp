//===-- Unittests for the DyadicFloat class -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/fenv_macros.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/dyadic_float.h"
#include "src/__support/big_int.h"
#include "src/__support/macros/properties/types.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/RoundingModeUtils.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

using DFloat128 = LIBC_NAMESPACE::fputil::DyadicFloat<128>;
using Float192 = LIBC_NAMESPACE::fputil::DyadicFloat<192>;
using Float256 = LIBC_NAMESPACE::fputil::DyadicFloat<256>;
using LIBC_NAMESPACE::Sign;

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
    DFType y(two *min_normal - min_subnormal);                                 \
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
