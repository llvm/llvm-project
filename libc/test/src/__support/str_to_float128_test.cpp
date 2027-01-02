//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for str_to_float<fputil::Float128>
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/float128.h"
#include "src/__support/integer_literals.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/types.h"
#include "str_to_fp_test.h"

#include <stddef.h>

namespace LIBC_NAMESPACE_DECL {

using LlvmLibcStrToFloat128Test = LlvmLibcStrToFloatTest<fputil::Float128>;
using LIBC_NAMESPACE::operator""_u128;

TEST_F(LlvmLibcStrToFloat128Test, EiselLemireFloat128Simple) {
  eisel_lemire_test(123, 0, 0x1ec00'00000000'00000000'00000000_u128, 16389);
  eisel_lemire_test(12345678901234568192u, 0,
                    0x156a9'5319d63e'18000000'00000000_u128, 16446);
}

TEST_F(LlvmLibcStrToFloat128Test, EiselLemireFloat128LongerMantissa) {
  eisel_lemire_test(0x12345678'12345678'12345678'12345678_u128, 0,
                    0x12345'67812345'67812345'67812345_u128, 16507);
  eisel_lemire_test(0x12345678'12345678'12345678'12345678_u128, 300,
                    0x1b2ee'afbcad5b'6cb8b445'1dfcde19_u128, 17503);
  eisel_lemire_test(0x12345678'12345678'12345678'12345678_u128, -300,
                    0x1861f'd734ec30'8afa7189'f0f7595f_u128, 15510);
}

TEST_F(LlvmLibcStrToFloat128Test, EiselLemireFloat128Fallback) {
  ASSERT_FALSE(internal::eisel_lemire<fputil::Float128>(
                   {0x5ce0e9a5'6015fec5'aadfa328'ae39b333_u128, 1})
                   .has_value());
}

TEST_F(LlvmLibcStrToFloat128Test, ClingerFastPathFloat128Simple) {
  clinger_fast_path_test(123, 0, 0x1ec00'00000000'00000000'00000000_u128,
                         16389);
  clinger_fast_path_test(1234567, 1, 0x178c2'8c000000'00000000'00000000_u128,
                         16406);
  clinger_fast_path_test(12345, -5, 0x1f9a6'b50b0f27'bb2fec56'd5cfaace_u128,
                         16379);
}

TEST_F(LlvmLibcStrToFloat128Test, Float128DirectedRounding) {
  // msb == 0: round bit set, sticky bits zero (2^113 + 1).
  eisel_lemire_test(0x20000'00000000'00000000'00000001_u128, 0,
                    0x10000'00000000'00000000'00000000_u128, 16496,
                    internal::RoundDirection::Down);
  eisel_lemire_test(0x20000'00000000'00000000'00000001_u128, 0,
                    0x10000'00000000'00000000'00000001_u128, 16496,
                    internal::RoundDirection::Up);
  // msb == 1: extra bit shifted out above HALFWAY_CONSTANT.
  eisel_lemire_test(0xcccc'cccccccc'cccccccc'cccccccd_u128, 1,
                    0x10000'00000000'00000000'00000000_u128, 16498,
                    internal::RoundDirection::Down);
  eisel_lemire_test(0xcccc'cccccccc'cccccccc'cccccccd_u128, 1,
                    0x10000'00000000'00000000'00000001_u128, 16498,
                    internal::RoundDirection::Up);
  // HPD fallback (exp_10 > 347), underflow, and overflow.
  simple_decimal_conversion_test("1.0000000000000000000000000000000000001e400",
                                 0x1b4ec'7f91973f'f3cb1ccf'26fbc177_u128, 17711,
                                 0, internal::RoundDirection::Down);
  simple_decimal_conversion_test("1.0000000000000000000000000000000000001e400",
                                 0x1b4ec'7f91973f'f3cb1ccf'26fbc178_u128, 17711,
                                 0, internal::RoundDirection::Up);
  simple_decimal_conversion_test("1e-4966", 0x0_u128, 0, ERANGE,
                                 internal::RoundDirection::Down);
  simple_decimal_conversion_test("1e-4966", 0x1_u128, 0, ERANGE,
                                 internal::RoundDirection::Up);
  simple_decimal_conversion_test("1e4933",
                                 0xffff'ffffffff'ffffffff'ffffffff_u128, 0x7ffe,
                                 ERANGE, internal::RoundDirection::Down);
  simple_decimal_conversion_test("1e4933", 0x0_u128, 0x7fff, ERANGE,
                                 internal::RoundDirection::Up);
  // binary_exp_to_float: 1 + 2^-113 + 2^-114 has both round and sticky bits.
  binary_exp_to_float_test(0x40000'00000000'00000000'00000003_u128, -114, false,
                           0x0_u128, 16383, 0, internal::RoundDirection::Down);
  binary_exp_to_float_test(0x40000'00000000'00000000'00000003_u128, -114, false,
                           0x1_u128, 16383, 0, internal::RoundDirection::Up);
  binary_exp_to_float_test(1_u128, 16384, false,
                           0xffff'ffffffff'ffffffff'ffffffff_u128, 0x7ffe,
                           ERANGE, internal::RoundDirection::Down);
  binary_exp_to_float_test(1_u128, 16384, false, 0x0_u128, 0x7fff, ERANGE,
                           internal::RoundDirection::Up);
  binary_exp_to_float_test(1_u128, -20000, false, 0x0_u128, 0, ERANGE,
                           internal::RoundDirection::Down);
  binary_exp_to_float_test(1_u128, -20000, false, 0x1_u128, 0, ERANGE,
                           internal::RoundDirection::Up);
}

#if defined(LIBC_TYPES_LONG_DOUBLE_IS_FLOAT128)

TEST_F(LlvmLibcStrToFloat128Test, ClingerConstsEqualLongDouble) {
  using F128Consts = internal::ClingerConsts<fputil::Float128>;
  using LDConsts = internal::ClingerConsts<long double>;

  EXPECT_EQ(F128Consts::EXACT_POWERS_OF_TEN, LDConsts::EXACT_POWERS_OF_TEN);
  EXPECT_EQ(F128Consts::DIGITS_IN_MANTISSA, LDConsts::DIGITS_IN_MANTISSA);
  EXPECT_EQ(
      fputil::FPBits<fputil::Float128>(F128Consts::MAX_EXACT_INT).uintval(),
      fputil::FPBits<long double>(LDConsts::MAX_EXACT_INT).uintval());

  constexpr size_t F128_LEN = sizeof(F128Consts::POWERS_OF_TEN_ARRAY) /
                              sizeof(F128Consts::POWERS_OF_TEN_ARRAY[0]);
  constexpr size_t LD_LEN = sizeof(LDConsts::POWERS_OF_TEN_ARRAY) /
                            sizeof(LDConsts::POWERS_OF_TEN_ARRAY[0]);
  ASSERT_EQ(F128_LEN, LD_LEN);
  for (size_t i = 0; i < F128_LEN; ++i) {
    EXPECT_EQ(
        fputil::FPBits<fputil::Float128>(F128Consts::POWERS_OF_TEN_ARRAY[i])
            .uintval(),
        fputil::FPBits<long double>(LDConsts::POWERS_OF_TEN_ARRAY[i])
            .uintval());
  }
}

#endif // defined(LIBC_TYPES_LONG_DOUBLE_IS_FLOAT128)

} // namespace LIBC_NAMESPACE_DECL
