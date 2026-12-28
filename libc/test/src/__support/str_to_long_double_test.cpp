//===-- Unittests for str_to_float<long double> ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "src/__support/macros/config.h"
#include "str_to_fp_test.h"

#include "src/__support/integer_literals.h"

namespace LIBC_NAMESPACE_DECL {

using LlvmLibcStrToLongDblTest = LlvmLibcStrToFloatTest<long double>;
using LIBC_NAMESPACE::operator""_u128;

#if defined(LIBC_TYPES_LONG_DOUBLE_IS_FLOAT64)

TEST_F(LlvmLibcStrToLongDblTest, EiselLemireFloat64AsLongDouble) {
  eisel_lemire_test(123, 0, 0x1EC00000000000, 1029);
}

TEST_F(LlvmLibcStrToLongDblTest, Float64LongDoubleDirectedRounding) {
  eisel_lemire_test(9007199254740993u, 0, 0x10000000000000, 1076,
                    internal::RoundDirection::Down);
  eisel_lemire_test(9007199254740993u, 0, 0x10000000000001, 1076,
                    internal::RoundDirection::Up);
  eisel_lemire_test(3602879701896397u, 1, 0x10000000000000, 1078,
                    internal::RoundDirection::Down);
  eisel_lemire_test(3602879701896397u, 1, 0x10000000000001, 1078,
                    internal::RoundDirection::Up);
  binary_exp_to_float_test(0x10000000000000cULL, -56, false, 0x0, 1023, 0,
                           internal::RoundDirection::Down);
  binary_exp_to_float_test(0x10000000000000cULL, -56, false, 0x1, 1023, 0,
                           internal::RoundDirection::Up);
}

#elif defined(LIBC_TYPES_LONG_DOUBLE_IS_X86_FLOAT80)

TEST_F(LlvmLibcStrToLongDblTest, EiselLemireFloat80Simple) {
  eisel_lemire_test(123, 0, 0xf600000000000000, 16389);
  eisel_lemire_test(12345678901234568192u, 0, 0xab54a98ceb1f0c00, 16446);
}

TEST_F(LlvmLibcStrToLongDblTest, EiselLemireFloat80LongerMantissa) {
#if __SIZEOF_LONG_DOUBLE__ == 16
  eisel_lemire_test(0x12345678'12345678'12345678'12345678_u128, 0,
                    0x91a2b3c091a2b3c1, 16507);
  eisel_lemire_test(0x12345678'12345678'12345678'12345678_u128, 300,
                    0xd97757de56adb65c, 17503);
  eisel_lemire_test(0x12345678'12345678'12345678'12345678_u128, -300,
                    0xc30feb9a7618457d, 15510);
#elif __SIZEOF_LONG_DOUBLE__ == 12
  eisel_lemire_test(0x12345678'12345678'12345678_u96, 0, 0x91a2b3c091a2b3c1,
                    16475);
  eisel_lemire_test(0x12345678'12345678'12345678_u96, 300, 0xd97757de56adb65c,
                    17471);
  eisel_lemire_test(0x12345678'12345678'12345678_u96, -300, 0xc30feb9a7618457d,
                    15478);
#else
#error "unhandled long double type"
#endif
}

// These tests check numbers at the edge of the DETAILED_POWERS_OF_TEN table.
// This doesn't reach very far into the range for long doubles, since it's sized
// for doubles and their 11 exponent bits, and not for long doubles and their
// 15 exponent bits. This is a known tradeoff, and was made because a proper
// long double table would be approximately 16 times longer (specifically the
// maximum exponent would need to be about 5000, leading to a 10,000 entry
// table). This would have significant memory and storage costs all the time to
// speed up a relatively uncommon path.
TEST_F(LlvmLibcStrToLongDblTest, EiselLemireFloat80TableLimits) {
  eisel_lemire_test(1, 347, 0xd13eb46469447567, 17535);
  eisel_lemire_test(1, -348, 0xfa8fd5a0081c0288, 15226);
}

TEST_F(LlvmLibcStrToLongDblTest, EiselLemireFloat80Fallback) {
  // This number is halfway between two possible results, and the algorithm
  // can't determine which is correct.
  ASSERT_FALSE(internal::eisel_lemire<long double>({12345678901234567890u, 1})
                   .has_value());

  // These numbers' exponents are out of range for the current powers of ten
  // table.
  ASSERT_FALSE(internal::eisel_lemire<long double>({1, 1000}).has_value());
  ASSERT_FALSE(internal::eisel_lemire<long double>({1, -1000}).has_value());
}

TEST_F(LlvmLibcStrToLongDblTest, ClingerFastPathFloat80Simple) {
  clinger_fast_path_test(123, 0, 0xf600000000000000, 16389);
  clinger_fast_path_test(1234567, 1, 0xbc61460000000000, 16406);
  clinger_fast_path_test(12345, -5, 0xfcd35a858793dd98, 16379);
}

TEST_F(LlvmLibcStrToLongDblTest, Float80DirectedRounding) {
#if __SIZEOF_LONG_DOUBLE__ == 16
  constexpr uint32_t EXP_ROUND_BIT = 16447;
  constexpr uint32_t EXP_MSB1 = 16449;
#elif __SIZEOF_LONG_DOUBLE__ == 12
  constexpr uint32_t EXP_ROUND_BIT = 16415;
  constexpr uint32_t EXP_MSB1 = 16417;
#else
#error "unhandled long double type"
#endif
  // msb == 0: round bit set, sticky bits zero (2^64 + 1).
  eisel_lemire_test(0x1'00000000'00000001_u128, 0, 0x8000000000000000,
                    EXP_ROUND_BIT, internal::RoundDirection::Down);
  eisel_lemire_test(0x1'00000000'00000001_u128, 0, 0x8000000000000001,
                    EXP_ROUND_BIT, internal::RoundDirection::Up);
  // msb == 1: extra bit shifted out above HALFWAY_CONSTANT.
  eisel_lemire_test(0x6666666666666669, 1, 0x8000000000000003, EXP_MSB1,
                    internal::RoundDirection::Down);
  eisel_lemire_test(0x6666666666666669, 1, 0x8000000000000004, EXP_MSB1,
                    internal::RoundDirection::Up);
  // HPD fallback (exp_10 > 347).
  simple_decimal_conversion_test("1.0000000000000000000001e400",
                                 0xda763fc8cb9ff9e5, 17711, 0,
                                 internal::RoundDirection::Down);
  simple_decimal_conversion_test("1.0000000000000000000001e400",
                                 0xda763fc8cb9ff9e6, 17711, 0,
                                 internal::RoundDirection::Up);
  simple_decimal_conversion_test("1e-4952", 0x0, 0, ERANGE,
                                 internal::RoundDirection::Down);
  simple_decimal_conversion_test("1e-4952", 0x1, 0, ERANGE,
                                 internal::RoundDirection::Up);
  simple_decimal_conversion_test("1e4933", 0x7fffffffffffffff, 0x7ffe, ERANGE,
                                 internal::RoundDirection::Down);
  simple_decimal_conversion_test("1e4933", 0x0, 0x7fff, ERANGE,
                                 internal::RoundDirection::Up);
  // binary_exp_to_float: 1 + 2^-64 + 2^-65 has both round and sticky bits set.
  binary_exp_to_float_test(0x2'00000000'00000003_u128, -65, false, 0x0, 16383,
                           0, internal::RoundDirection::Down);
  binary_exp_to_float_test(0x2'00000000'00000003_u128, -65, false, 0x1, 16383,
                           0, internal::RoundDirection::Up);
  binary_exp_to_float_test(1, 16384, false, 0x7fffffffffffffff, 0x7ffe, ERANGE,
                           internal::RoundDirection::Down);
  binary_exp_to_float_test(1, 16384, false, 0x0, 0x7fff, ERANGE,
                           internal::RoundDirection::Up);
  binary_exp_to_float_test(1, -20000, false, 0x0, 0, ERANGE,
                           internal::RoundDirection::Down);
  binary_exp_to_float_test(1, -20000, false, 0x1, 0, ERANGE,
                           internal::RoundDirection::Up);
}

#elif defined(LIBC_TYPES_LONG_DOUBLE_IS_FLOAT128)

TEST_F(LlvmLibcStrToLongDblTest, EiselLemireFloat128Simple) {
  eisel_lemire_test(123, 0, 0x1ec00'00000000'00000000'00000000_u128, 16389);
  eisel_lemire_test(12345678901234568192u, 0,
                    0x156a9'5319d63e'18000000'00000000_u128, 16446);
}

TEST_F(LlvmLibcStrToLongDblTest, EiselLemireFloat128LongerMantissa) {
  eisel_lemire_test(0x12345678'12345678'12345678'12345678_u128, 0,
                    0x12345'67812345'67812345'67812345_u128, 16507);
  eisel_lemire_test(0x12345678'12345678'12345678'12345678_u128, 300,
                    0x1b2ee'afbcad5b'6cb8b445'1dfcde19_u128, 17503);
  eisel_lemire_test(0x12345678'12345678'12345678'12345678_u128, -300,
                    0x1861f'd734ec30'8afa7189'f0f7595f_u128, 15510);
}

TEST_F(LlvmLibcStrToLongDblTest, EiselLemireFloat128Fallback) {
  ASSERT_FALSE(internal::eisel_lemire<long double>(
                   {0x5ce0e9a5'6015fec5'aadfa328'ae39b333_u128, 1})
                   .has_value());
}

TEST_F(LlvmLibcStrToLongDblTest, ClingerFastPathFloat128Simple) {
  clinger_fast_path_test(123, 0, 0x1ec00'00000000'00000000'00000000_u128,
                         16389);
  clinger_fast_path_test(1234567, 1, 0x178c2'8c000000'00000000'00000000_u128,
                         16406);
  clinger_fast_path_test(12345, -5, 0x1f9a6'b50b0f27'bb2fec56'd5cfaace_u128,
                         16379);
}

TEST_F(LlvmLibcStrToLongDblTest, Float128LongDoubleDirectedRounding) {
  eisel_lemire_test(0x20000'00000000'00000000'00000001_u128, 0,
                    0x10000'00000000'00000000'00000000_u128, 16496,
                    internal::RoundDirection::Down);
  eisel_lemire_test(0x20000'00000000'00000000'00000001_u128, 0,
                    0x10000'00000000'00000000'00000001_u128, 16496,
                    internal::RoundDirection::Up);
  eisel_lemire_test(0xcccc'cccccccc'cccccccc'cccccccd_u128, 1,
                    0x10000'00000000'00000000'00000000_u128, 16498,
                    internal::RoundDirection::Down);
  eisel_lemire_test(0xcccc'cccccccc'cccccccc'cccccccd_u128, 1,
                    0x10000'00000000'00000000'00000001_u128, 16498,
                    internal::RoundDirection::Up);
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
  binary_exp_to_float_test(0x40000'00000000'00000000'00000003_u128, -114, false,
                           0x0_u128, 16383, 0, internal::RoundDirection::Down);
  binary_exp_to_float_test(0x40000'00000000'00000000'00000003_u128, -114, false,
                           0x1_u128, 16383, 0, internal::RoundDirection::Up);
}

#else
#error "Unknown long double type"
#endif

} // namespace LIBC_NAMESPACE_DECL
