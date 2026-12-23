//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for the Float16 emulated type.
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/float16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPCommon.h"

using Float16 = LIBC_NAMESPACE::fputil::Float16;
using Float16Bits = LIBC_NAMESPACE::fputil::FPBits<Float16>;
using LlvmLibcFloat16ConversionTest = LIBC_NAMESPACE::testing::FPTest<Float16>;

// range: [0, inf]
static constexpr uint16_t POS_START = 0x0000U;
static constexpr uint16_t POS_STOP = 0x7c00U;

// range: [-0, -inf]
static constexpr uint16_t NEG_START = 0x8000U;
static constexpr uint16_t NEG_STOP = 0xfc00U;

using MPFRNumber = LIBC_NAMESPACE::testing::mpfr::MPFRNumber;

TEST_F(LlvmLibcFloat16ConversionTest, ToFloatPositiveRange) {
  for (uint16_t bits = POS_START; bits <= POS_STOP; bits++) {
    Float16 f16_num = Float16Bits(bits).get_val();
    MPFRNumber mpfr_num{f16_num};

    // float16 to float
    float mpfr_float = mpfr_num.as<float>();
    EXPECT_FP_EQ_ALL_ROUNDING(mpfr_float, static_cast<float>(f16_num));

    // float to float16
    Float16 f16_from_float{mpfr_float};
    MPFRNumber mpfr_num_2{mpfr_float};
    Float16 mpfr_f16 = mpfr_num_2.as<Float16>();
    EXPECT_FP_EQ_ALL_ROUNDING(mpfr_f16, f16_from_float);
  }
}

TEST_F(LlvmLibcFloat16ConversionTest, ToFloatNegativeRange) {
  for (uint16_t bits = NEG_START; bits <= NEG_STOP; bits++) {
    Float16 f16_num = Float16Bits(bits).get_val();
    MPFRNumber mpfr_num{f16_num};

    // float16 to float
    float mpfr_float = mpfr_num.as<float>();
    EXPECT_FP_EQ_ALL_ROUNDING(mpfr_float, static_cast<float>(f16_num));

    // float to float16
    Float16 f16_from_float{mpfr_float};
    MPFRNumber mpfr_num_2{mpfr_float};
    Float16 mpfr_f16 = mpfr_num_2.as<Float16>();
    EXPECT_FP_EQ_ALL_ROUNDING(mpfr_f16, f16_from_float);
  }
}

TEST_F(LlvmLibcFloat16ConversionTest, FromInteger) {
  constexpr int RANGE = 1'234;
  for (int i = -RANGE; i <= RANGE; i++) {
    Float16 mpfr_f16 = MPFRNumber(i).as<Float16>();
    Float16 libc_f16{i};
    EXPECT_FP_EQ_ALL_ROUNDING(mpfr_f16, libc_f16);
  }
}

TEST_F(LlvmLibcFloat16ConversionTest, FromIntegerMinValue) {
  // 8-bit integers are narrower than Float16's significand.
  EXPECT_FP_EQ(Float16(-128.0f),
               Float16(LIBC_NAMESPACE::cpp::numeric_limits<int8_t>::min()));
  EXPECT_FP_EQ(Float16(255.0f),
               Float16(LIBC_NAMESPACE::cpp::numeric_limits<uint8_t>::max()));
  EXPECT_FP_EQ(Float16(-32768.0f),
               Float16(LIBC_NAMESPACE::cpp::numeric_limits<int16_t>::min()));
  EXPECT_FP_EQ(neg_inf,
               Float16(LIBC_NAMESPACE::cpp::numeric_limits<int32_t>::min()));
  EXPECT_FP_EQ(neg_inf,
               Float16(LIBC_NAMESPACE::cpp::numeric_limits<int64_t>::min()));
}

TEST_F(LlvmLibcFloat16ConversionTest, CompoundAssignmentOperators) {
  constexpr Float16 VAL[] = {zero,          neg_zero,       inf,
                             neg_inf,       min_normal,     max_normal,
                             Float16(1.0f), Float16(-1.0f), Float16(2.0f),
                             Float16(3.0f)};
  // *=
  for (const Float16 &x : VAL) {
    for (const Float16 &y : VAL) {
      Float16 a = x, b = y;
      MPFRNumber mpfr_a{a}, mpfr_b{b};
      MPFRNumber mpfr_c = mpfr_a.mul(mpfr_b);
      Float16 mpfr_f16 = mpfr_c.as<Float16>();
      a *= b;
      Float16 libc_f16 = a;
      EXPECT_FP_EQ_ALL_ROUNDING(mpfr_f16, libc_f16);
    }
  }
  // /=
  for (const Float16 &x : VAL) {
    for (const Float16 &y : VAL) {
      Float16 a = x, b = y;
      MPFRNumber mpfr_a{a}, mpfr_b{b};
      MPFRNumber mpfr_c = mpfr_a.div(mpfr_b);
      Float16 mpfr_f16 = mpfr_c.as<Float16>();
      a /= b;
      Float16 libc_f16 = a;
      EXPECT_FP_EQ_ALL_ROUNDING(mpfr_f16, libc_f16);
    }
  }
  // +=
  for (const Float16 &x : VAL) {
    for (const Float16 &y : VAL) {
      Float16 a = x, b = y;
      MPFRNumber mpfr_a{a}, mpfr_b{b};
      MPFRNumber mpfr_c = mpfr_a.add(mpfr_b);
      Float16 mpfr_f16 = mpfr_c.as<Float16>();
      a += b;
      Float16 libc_f16 = a;
      EXPECT_FP_EQ_ALL_ROUNDING(mpfr_f16, libc_f16);
    }
  }
  // -=
  for (const Float16 &x : VAL) {
    for (const Float16 &y : VAL) {
      Float16 a = x, b = y;
      MPFRNumber mpfr_a{a}, mpfr_b{b};
      MPFRNumber mpfr_c = mpfr_a.sub(mpfr_b);
      Float16 mpfr_f16 = mpfr_c.as<Float16>();
      a -= b;
      Float16 libc_f16 = a;
      EXPECT_FP_EQ_ALL_ROUNDING(mpfr_f16, libc_f16);
    }
  }
}

TEST_F(LlvmLibcFloat16ConversionTest, Operators) {
  Float16 a(1.0f), b(1.0f), c(2.0f), d(3.0f), pa(1.0f), na(-1.0f);

  // Comparison operators.
  ASSERT_TRUE(a == b);
  ASSERT_TRUE(a == Float16(1.0));
  ASSERT_TRUE(a != c);
  ASSERT_TRUE(b != c);
  ASSERT_TRUE(c > b);
  ASSERT_TRUE(a >= b);
  ASSERT_TRUE(b <= c);
  ASSERT_TRUE(a < c);
  ASSERT_TRUE(na < pa);

  // Unary operators.
  ASSERT_TRUE(-pa == na);
  ASSERT_TRUE(-(-pa) == pa);

  // Binary operators.
  ASSERT_TRUE((a + b) == c);
  ASSERT_TRUE((a - b) == Float16(0.0f));
  ASSERT_TRUE((c * d) == Float16(6.0f));
  ASSERT_TRUE((Float16(6.0f) / d) == Float16(2.0f));
}

TEST_F(LlvmLibcFloat16ConversionTest, SpecialValues) {
  Float16 nan = Float16Bits::quiet_nan().get_val();

  ASSERT_TRUE(zero == neg_zero); // +0.0 == -0.0
  ASSERT_FALSE(zero < neg_zero);
  ASSERT_TRUE(inf == inf);
  ASSERT_TRUE(-inf == neg_inf);
  ASSERT_TRUE(neg_inf < max_normal);
  ASSERT_TRUE((inf + Float16(1.0f)) == inf);
  ASSERT_TRUE((inf + inf) == inf);

  // Unary minus flips the sign bit of zero and NaN too.
  ASSERT_TRUE(Float16Bits(-zero).is_neg());
  ASSERT_TRUE(Float16Bits(-nan).is_neg());
  ASSERT_TRUE(Float16Bits(-nan).is_nan());

  // NaN compares unordered with everything, including itself.
  ASSERT_TRUE(nan != nan);
  ASSERT_FALSE(nan == nan);
  ASSERT_FALSE(nan < Float16(0.0f));
  ASSERT_FALSE(nan > Float16(0.0f));
  ASSERT_FALSE(nan <= nan);
  ASSERT_FALSE(nan >= nan);
  ASSERT_TRUE(nan != Float16(0.0f));
}

TEST_F(LlvmLibcFloat16ConversionTest, IntegerConversion) {
  using LIBC_NAMESPACE::fputil::clear_except;
  using LIBC_NAMESPACE::fputil::test_except;
  constexpr int INT_MAX_V = LIBC_NAMESPACE::cpp::numeric_limits<int>::max();
  constexpr int INT_MIN_V = LIBC_NAMESPACE::cpp::numeric_limits<int>::min();

  // Float16 to Integer conversion test
  // In-range values truncate toward zero and raise no exception.
  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(Float16(0.0f)), 0);
  ASSERT_EQ(static_cast<int>(Float16(-0.0f)), 0);
  ASSERT_EQ(static_cast<int>(Float16(0.5f)), 0);
  ASSERT_EQ(static_cast<int>(Float16(-0.5f)), 0);
  ASSERT_EQ(static_cast<int>(Float16(1.5f)), 1);
  ASSERT_EQ(static_cast<int>(Float16(-1.5f)), -1);
  ASSERT_EQ(static_cast<unsigned>(Float16(7.0f)), 7U);
  ASSERT_EQ(static_cast<int>(max_normal), 65504);
  ASSERT_EQ(static_cast<int>(neg_max_normal), -65504);
  EXPECT_EQ(test_except(FE_INVALID), 0);

  // Border values of narrow integer types still fit.
  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(static_cast<int8_t>(Float16(127))), 127);
  ASSERT_EQ(static_cast<int>(static_cast<int8_t>(Float16(-128))), -128);
  ASSERT_EQ(static_cast<int>(static_cast<uint8_t>(Float16(255))), 255);
  // 32752 is the largest Float16 value below 2^15.
  ASSERT_EQ(static_cast<int>(static_cast<int16_t>(Float16(32752))), 32752);
  ASSERT_EQ(static_cast<int>(static_cast<int16_t>(Float16(-32768))), -32768);
  ASSERT_EQ(static_cast<int>(static_cast<uint16_t>(max_normal)), 65504);
  EXPECT_EQ(test_except(FE_INVALID), 0);

  // Values too large for the target type saturate and raise FE_INVALID.
  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(static_cast<int8_t>(Float16(128))), 127);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(static_cast<int8_t>(Float16(-129))), -128);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(static_cast<uint8_t>(Float16(256))), 255);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(static_cast<int16_t>(Float16(32768))), 32767);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(static_cast<int16_t>(neg_max_normal)), -32768);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  // Negative values in (-1, 0] truncate to 0 in an unsigned type.
  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(static_cast<uint8_t>(Float16(-0.5f))), 0);
  ASSERT_EQ(static_cast<unsigned>(Float16(-0.0f)), 0U);
  EXPECT_EQ(test_except(FE_INVALID), 0);

  // Values <= -1 do not fit in an unsigned type: they saturate to 0 and raise
  // FE_INVALID.
  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(static_cast<uint8_t>(Float16(-1))), 0);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(static_cast<uint8_t>(Float16(-256))), 0);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<unsigned>(neg_max_normal), 0U);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  // inf and NaN saturate by sign and raise FE_INVALID.
  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(inf), INT_MAX_V);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(neg_inf), INT_MIN_V);
  EXPECT_FP_EXCEPTION(FE_INVALID);

  clear_except(FE_ALL_EXCEPT);
  ASSERT_EQ(static_cast<int>(Float16Bits::quiet_nan().get_val()), INT_MAX_V);
  EXPECT_FP_EXCEPTION(FE_INVALID);
}
