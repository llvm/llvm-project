//===-- Unittests for str_to_float<float> ---------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "src/__support/macros/config.h"
#include "str_to_fp_test.h"
#include "test/UnitTest/RoundingModeUtils.h"

namespace LIBC_NAMESPACE_DECL {

using LlvmLibcStrToFltTest = LlvmLibcStrToFloatTest<float>;

TEST_F(LlvmLibcStrToFltTest, ClingerFastPathFloat32Simple) {
  clinger_fast_path_test(123, 0, 0xf60000, 133);
  clinger_fast_path_test(1234567, 1, 0xbc6146, 150);
  clinger_fast_path_test(12345, -5, 0xfcd35b, 123);
}

TEST_F(LlvmLibcStrToFltTest, ClingerFastPathFloat32ExtendedExp) {
  clinger_fast_path_test(1, 15, 0xe35fa9, 176);
  clinger_fast_path_test(1, 17, 0xb1a2bc, 183);
  clinger_fast_path_fails_test(10, 17);
  clinger_fast_path_fails_test(1, 50);
}

TEST_F(LlvmLibcStrToFltTest, ClingerFastPathFloat32NegativeExp) {
  clinger_fast_path_test(1, -5, 0xa7c5ac, 110);
  clinger_fast_path_test(1, -5, 0xa7c5ac, 110, internal::RoundDirection::Up);
  clinger_fast_path_test(1, -5, 0xa7c5ac, 110, internal::RoundDirection::Down);
  clinger_fast_path_test(1, -10, 0xdbe6ff, 93);
  clinger_fast_path_fails_test(1, -15);
  clinger_fast_path_fails_test(1, INT32_MIN);
}

// Check the fallback states for the algorithm:
TEST_F(LlvmLibcStrToFltTest, EiselLemireFallbackStates) {
  // This number can't be evaluated by Eisel-Lemire since it's exactly 1024 away
  // from both of its closest floating point approximations
  // (12345678901234548736 and 12345678901234550784)
  ASSERT_FALSE(internal::eisel_lemire<float>({20040229, 0}).has_value());
}

TEST_F(LlvmLibcStrToFltTest, SimpleDecimalConversion32SpecificFailures) {
  simple_decimal_conversion_test(
      "1.4012984643248170709237295832899161312802619418765e-45", 0x1, 0,
      ERANGE);
  simple_decimal_conversion_test(
      "7."
      "006492321624085354618647916449580656401309709382578858785341419448955413"
      "42930300743319094181060791015625e-46",
      0x0, 0, ERANGE);
}

TEST_F(LlvmLibcStrToFltTest, SimpleDecimalConversion32HugeExponents) {
  // Decimal points beyond the valid input range of exp10_to_exp2 (646456636)
  // must still be classified as out of range, and do so without looping.
  simple_decimal_conversion_test("1e646456636", 0, 0xff, ERANGE);
  simple_decimal_conversion_test("1e1000000000", 0, 0xff, ERANGE);
  simple_decimal_conversion_test("16777217e2147483647", 0, 0xff, ERANGE);
  simple_decimal_conversion_test("1e-646456636", 0, 0, ERANGE);
  simple_decimal_conversion_test("1e-2147483647", 0, 0, ERANGE);
}

TEST_F(LlvmLibcStrToFltTest, SimpleDecimalConversionExtraTypes) {
  uint32_t float_output_mantissa = 0;
  uint32_t output_exp2 = 0;

  auto float_result =
      internal::simple_decimal_conversion<float>("123456789012345678900");
  float_output_mantissa = float_result.num.mantissa;
  output_exp2 = static_cast<uint32_t>(float_result.num.exponent);
  EXPECT_EQ(float_output_mantissa, uint32_t(0xd629d4));
  EXPECT_EQ(output_exp2, uint32_t(193));
  EXPECT_EQ(float_result.error, 0);
}

TEST_F(LlvmLibcStrToFltTest, EiselLemireFloat32DirectedRounding) {
  // msb == 0: round bit set, sticky bits zero (16777217).
  eisel_lemire_test(16777217u, 0, 0x800000u, 151,
                    internal::RoundDirection::Down);
  eisel_lemire_test(16777217u, 0, 0x800001u, 151, internal::RoundDirection::Up);
  // msb == 1: extra bit shifted out above halfway_constant (6710889e1).
  eisel_lemire_test(6710889u, 1, 0x800003u, 153,
                    internal::RoundDirection::Down);
  eisel_lemire_test(6710889u, 1, 0x800004u, 153, internal::RoundDirection::Up);
}

TEST_F(LlvmLibcStrToFltTest, SimpleDecimalConversion32DirectedRounding) {
  simple_decimal_conversion_test("16777217.00000000000000000001", 0x800000u,
                                 151, 0, internal::RoundDirection::Down);
  simple_decimal_conversion_test("16777217.00000000000000000001", 0x800001u,
                                 151, 0, internal::RoundDirection::Up);
  simple_decimal_conversion_test("1e-46", 0x0u, 0, ERANGE,
                                 internal::RoundDirection::Down);
  simple_decimal_conversion_test("1e-46", 0x1u, 0, ERANGE,
                                 internal::RoundDirection::Up);
  simple_decimal_conversion_test("1e40", 0x7fffffu, 0xfe, ERANGE,
                                 internal::RoundDirection::Down);
  simple_decimal_conversion_test("1e40", 0x0u, 0xff, ERANGE,
                                 internal::RoundDirection::Up);
}

TEST_F(LlvmLibcStrToFltTest, BinaryExpToFloat32DirectedRounding) {
  // 0x1.0000018p0 has both round and sticky bits set.
  binary_exp_to_float_test(0x10000018u, -28, false, 0x0u, 127, 0,
                           internal::RoundDirection::Down);
  binary_exp_to_float_test(0x10000018u, -28, false, 0x1u, 127, 0,
                           internal::RoundDirection::Up);
  binary_exp_to_float_test(0x10000018u, -28, false, 0x1u, 127, 0,
                           internal::RoundDirection::Nearest);
  // Overflow and underflow boundaries.
  binary_exp_to_float_test(1u, 128, false, 0x7fffffu, 0xfe, ERANGE,
                           internal::RoundDirection::Down);
  binary_exp_to_float_test(1u, 128, false, 0x0u, 0xff, ERANGE,
                           internal::RoundDirection::Up);
  binary_exp_to_float_test(1u, -200, false, 0x0u, 0, ERANGE,
                           internal::RoundDirection::Down);
  binary_exp_to_float_test(1u, -200, false, 0x1u, 0, ERANGE,
                           internal::RoundDirection::Up);
}

TEST_F(LlvmLibcStrToFltTest, ClingerFastPathFloat32DirectedRounding) {
  using fputil::testing::ForceRoundingMode;
  using fputil::testing::RoundingMode;
  auto expect_res = [&](cpp::optional<internal::ExpandedFloat<float>> res,
                        uint32_t mant, int32_t exp) {
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->mantissa, mant);
    EXPECT_EQ(res->exponent, exp);
  };

  {
    ForceRoundingMode r(RoundingMode::Downward);
    if (r.success) {
      expect_res(internal::clinger_fast_path<float>(
                     {1, -1}, internal::RoundDirection::Down),
                 0xccccccu, 123);
      expect_res(internal::clinger_fast_path<float>(
                     {1, -1}, internal::RoundDirection::Up),
                 0xcccccdu, 123);
      expect_res(internal::clinger_fast_path<float>(
                     {123, 0}, internal::RoundDirection::Down),
                 0xf60000u, 133);
    }
  }
  {
    ForceRoundingMode r(RoundingMode::Upward);
    if (r.success) {
      expect_res(internal::clinger_fast_path<float>(
                     {1, 11}, internal::RoundDirection::Down),
                 0xba43b7u, 163);
      expect_res(internal::clinger_fast_path<float>(
                     {1, 11}, internal::RoundDirection::Up),
                 0xba43b8u, 163);
    }
  }
  {
    ForceRoundingMode r(RoundingMode::TowardZero);
    if (r.success) {
      expect_res(internal::clinger_fast_path<float>(
                     {1, -1}, internal::RoundDirection::Down),
                 0xccccccu, 123);
    }
  }
}

} // namespace LIBC_NAMESPACE_DECL
