//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for BigInt, UInt, and Int.
///
//===----------------------------------------------------------------------===//

#include "src/__support/CPP/optional.h"
#include "src/__support/big_int.h"
#include "src/__support/integer_literals.h" // parse_unsigned_bigint
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/types.h" // LIBC_TYPES_HAS_INT128

#include "hdr/math_macros.h" // HUGE_VALF, HUGE_VALF
#include "test/UnitTest/Test.h"

namespace LIBC_NAMESPACE_DECL {

enum Value { ZERO, ONE, TWO, MIN, MAX };

template <typename T> auto create(Value value) {
  switch (value) {
  case ZERO:
    return T(0);
  case ONE:
    return T(1);
  case TWO:
    return T(2);
  case MIN:
    return T::min();
  case MAX:
    return T::max();
  }
  __builtin_unreachable();
}

using BigIntTypes = testing::Types< //
#ifdef LIBC_TYPES_HAS_INT64
    BigInt<64, false, uint64_t>, // 64-bits unsigned (1 x uint64_t)
    BigInt<64, true, uint64_t>,  // 64-bits   signed (1 x uint64_t)
#endif
#ifdef LIBC_TYPES_HAS_INT128
    BigInt<128, false, __uint128_t>, // 128-bits unsigned (1 x __uint128_t)
    BigInt<128, true, __uint128_t>,  // 128-bits   signed (1 x __uint128_t)
#endif
    BigInt<16, false, uint16_t>, // 16-bits unsigned (1 x uint16_t)
    BigInt<16, true, uint16_t>,  // 16-bits   signed (1 x uint16_t)
    BigInt<64, false, uint16_t>, // 64-bits unsigned (4 x uint16_t)
    BigInt<64, true, uint16_t>   // 64-bits   signed (4 x uint16_t)
    >;

template <typename T>
class LlvmLibcTypedUIntClassTest : public testing::Test {};
TYPED_TEST_SUITE(LlvmLibcTypedUIntClassTest, BigIntTypes);

#define ASSERT_SAME(A, B) ASSERT_TRUE((A) == (B))

TYPED_TEST(LlvmLibcTypedUIntClassTest, Additions) {
  using T = TypeParam;
  ASSERT_SAME(create<T>(ZERO) + create<T>(ZERO), create<T>(ZERO));
  ASSERT_SAME(create<T>(ONE) + create<T>(ZERO), create<T>(ONE));
  ASSERT_SAME(create<T>(ZERO) + create<T>(ONE), create<T>(ONE));
  ASSERT_SAME(create<T>(ONE) + create<T>(ONE), create<T>(TWO));
  // 2's complement addition works for signed and unsigned types.
  // - unsigned : 0xff + 0x01 = 0x00 (255 + 1 = 0)
  // -   signed : 0xef + 0x01 = 0xf0 (127 + 1 = -128)
  ASSERT_SAME(create<T>(MAX) + create<T>(ONE), create<T>(MIN));
}

TYPED_TEST(LlvmLibcTypedUIntClassTest, Subtraction) {
  using T = TypeParam;
  ASSERT_SAME(create<T>(ZERO) - create<T>(ZERO), create<T>(ZERO));
  ASSERT_SAME(create<T>(ONE) - create<T>(ONE), create<T>(ZERO));
  ASSERT_SAME(create<T>(ONE) - create<T>(ZERO), create<T>(ONE));
  // 2's complement subtraction works for signed and unsigned types.
  // - unsigned : 0x00 - 0x01 = 0xff (   0 - 1 = 255)
  // -   signed : 0xf0 - 0x01 = 0xef (-128 - 1 = 127)
  ASSERT_SAME(create<T>(MIN) - create<T>(ONE), create<T>(MAX));
}

TYPED_TEST(LlvmLibcTypedUIntClassTest, Multiplication) {
  using T = TypeParam;
  ASSERT_SAME(create<T>(ZERO) * create<T>(ZERO), create<T>(ZERO));
  ASSERT_SAME(create<T>(ZERO) * create<T>(ONE), create<T>(ZERO));
  ASSERT_SAME(create<T>(ONE) * create<T>(ZERO), create<T>(ZERO));
  ASSERT_SAME(create<T>(ONE) * create<T>(ONE), create<T>(ONE));
  ASSERT_SAME(create<T>(ONE) * create<T>(TWO), create<T>(TWO));
  ASSERT_SAME(create<T>(TWO) * create<T>(ONE), create<T>(TWO));
  // - unsigned : 0xff x 0xff = 0x01 (mod 0xff)
  // -   signed : 0xef x 0xef = 0x01 (mod 0xff)
  ASSERT_SAME(create<T>(MAX) * create<T>(MAX), create<T>(ONE));
}

template <typename T> void print(const char *msg, T value) {
  testing::tlog << msg;
  IntegerToString<T, radix::Hex> buffer(value);
  testing::tlog << buffer.view() << "\n";
}

TEST(LlvmLibcUIntClassTest, SignedAddSub) {
  // Computations performed by https://www.wolframalpha.com/
  using T = BigInt<128, true, uint32_t>;
  const T a = parse_bigint<T>("1927508279017230597");
  const T b = parse_bigint<T>("278789278723478925");
  const T s = parse_bigint<T>("2206297557740709522");
  // Addition
  ASSERT_SAME(a + b, s);
  ASSERT_SAME(b + a, s); // commutative
  // Subtraction
  ASSERT_SAME(a - s, -b);
  ASSERT_SAME(s - a, b);
}

TEST(LlvmLibcUIntClassTest, SignedMulDiv) {
  // Computations performed by https://www.wolframalpha.com/
  using T = BigInt<128, true, uint16_t>;
  struct {
    const char *a;
    const char *b;
    const char *mul;
  } const test_cases[] = {{"-4", "3", "-12"},
                          {"-3", "-3", "9"},
                          {"1927508279017230597", "278789278723478925",
                           "537368642840747885329125014794668225"}};
  for (auto tc : test_cases) {
    const T a = parse_bigint<T>(tc.a);
    const T b = parse_bigint<T>(tc.b);
    const T mul = parse_bigint<T>(tc.mul);
    // Multiplication
    ASSERT_SAME(a * b, mul);
    ASSERT_SAME(b * a, mul);   // commutative
    ASSERT_SAME(a * -b, -mul); // sign
    ASSERT_SAME(-a * b, -mul); // sign
    ASSERT_SAME(-a * -b, mul); // sign
    // Division
    ASSERT_SAME(mul / a, b);
    ASSERT_SAME(mul / b, a);
    ASSERT_SAME(-mul / a, -b); // sign
    ASSERT_SAME(mul / -a, -b); // sign
    ASSERT_SAME(-mul / -a, b); // sign
  }
}

TYPED_TEST(LlvmLibcTypedUIntClassTest, Division) {
  using T = TypeParam;
  ASSERT_SAME(create<T>(ZERO) / create<T>(ONE), create<T>(ZERO));
  ASSERT_SAME(create<T>(MAX) / create<T>(ONE), create<T>(MAX));
  ASSERT_SAME(create<T>(MAX) / create<T>(MAX), create<T>(ONE));
  ASSERT_SAME(create<T>(ONE) / create<T>(ONE), create<T>(ONE));
  if constexpr (T::SIGNED) {
    // Special case found by fuzzing.
    ASSERT_SAME(create<T>(MIN) / create<T>(MIN), create<T>(ONE));
  }
  // - unsigned : 0xff / 0x02 = 0x7f
  // -   signed : 0xef / 0x02 = 0x77
  ASSERT_SAME(create<T>(MAX) / create<T>(TWO), (create<T>(MAX) >> 1));

  using word_type = typename T::word_type;
  const T zero_one_repeated = T::all_ones() / T(0xff);
  const word_type pattern = word_type(~0) / word_type(0xff);
  for (const word_type part : zero_one_repeated.val) {
    if constexpr (T::SIGNED == false) {
      EXPECT_EQ(part, pattern);
    }
  }
}

TYPED_TEST(LlvmLibcTypedUIntClassTest, is_neg) {
  using T = TypeParam;
  EXPECT_FALSE(create<T>(ZERO).is_neg());
  EXPECT_FALSE(create<T>(ONE).is_neg());
  EXPECT_FALSE(create<T>(TWO).is_neg());
  EXPECT_EQ(create<T>(MIN).is_neg(), T::SIGNED);
  EXPECT_FALSE(create<T>(MAX).is_neg());
}

TYPED_TEST(LlvmLibcTypedUIntClassTest, Masks) {
  using T = TypeParam;
  if constexpr (!T::SIGNED) {
    constexpr size_t BITS = T::BITS;
    // mask_trailing_ones
    ASSERT_SAME((mask_trailing_ones<T, 0>()), T::zero());
    ASSERT_SAME((mask_trailing_ones<T, 1>()), T::one());
    ASSERT_SAME((mask_trailing_ones<T, BITS - 1>()), T::all_ones() >> 1);
    ASSERT_SAME((mask_trailing_ones<T, BITS>()), T::all_ones());
    // mask_leading_ones
    ASSERT_SAME((mask_leading_ones<T, 0>()), T::zero());
    ASSERT_SAME((mask_leading_ones<T, 1>()), T::one() << (BITS - 1));
    ASSERT_SAME((mask_leading_ones<T, BITS - 1>()), T::all_ones() - T::one());
    ASSERT_SAME((mask_leading_ones<T, BITS>()), T::all_ones());
    // mask_trailing_zeros
    ASSERT_SAME((mask_trailing_zeros<T, 0>()), T::all_ones());
    ASSERT_SAME((mask_trailing_zeros<T, 1>()), T::all_ones() - T::one());
    ASSERT_SAME((mask_trailing_zeros<T, BITS - 1>()), T::one() << (BITS - 1));
    ASSERT_SAME((mask_trailing_zeros<T, BITS>()), T::zero());
    // mask_trailing_zeros
    ASSERT_SAME((mask_leading_zeros<T, 0>()), T::all_ones());
    ASSERT_SAME((mask_leading_zeros<T, 1>()), T::all_ones() >> 1);
    ASSERT_SAME((mask_leading_zeros<T, BITS - 1>()), T::one());
    ASSERT_SAME((mask_leading_zeros<T, BITS>()), T::zero());
  }
}

TYPED_TEST(LlvmLibcTypedUIntClassTest, CountBits) {
  using T = TypeParam;
  if constexpr (!T::SIGNED) {
    for (size_t i = 0; i < T::BITS; ++i) {
      const auto l_one = T::all_ones() << i; // 0b111...000
      const auto r_one = T::all_ones() >> i; // 0b000...111
      const int zeros = static_cast<int>(i);
      const int ones = static_cast<int>(T::BITS - static_cast<size_t>(zeros));
      ASSERT_EQ(cpp::countr_one(r_one), ones);
      ASSERT_EQ(cpp::countl_one(l_one), ones);
      ASSERT_EQ(cpp::countr_zero(l_one), zeros);
      ASSERT_EQ(cpp::countl_zero(r_one), zeros);
    }
  }
}

using LL_UInt16 = UInt<16>;
using LL_UInt32 = UInt<32>;
using LL_UInt64 = UInt<64>;
// We want to test UInt<128> explicitly. So, for
// convenience, we use a sugar which does not conflict with the UInt128 type
// which can resolve to __uint128_t if the platform has it.
using LL_UInt128 = UInt<128>;
using LL_UInt192 = UInt<192>;
using LL_UInt256 = UInt<256>;
using LL_UInt320 = UInt<320>;
using LL_UInt512 = UInt<512>;
using LL_UInt1024 = UInt<1024>;

using LL_Int128 = Int<128>;
using LL_Int192 = Int<192>;

TEST(LlvmLibcUIntClassTest, BitCastToFromDouble) {
  static_assert(cpp::is_trivially_copyable<LL_UInt64>::value);
  static_assert(sizeof(LL_UInt64) == sizeof(double));
  const double inf = HUGE_VAL;
  const double max = DBL_MAX;
  const double array[] = {0.0, 0.1, 1.0, max, inf};
  for (double value : array) {
    LL_UInt64 back = cpp::bit_cast<LL_UInt64>(value);
    double forth = cpp::bit_cast<double>(back);
    EXPECT_TRUE(value == forth);
  }
}

#ifdef LIBC_TYPES_HAS_INT128
TEST(LlvmLibcUIntClassTest, BitCastToFromNativeUint128) {
  static_assert(cpp::is_trivially_copyable<LL_UInt128>::value);
  static_assert(sizeof(LL_UInt128) == sizeof(__uint128_t));
  const __uint128_t array[] = {0, 1, ~__uint128_t(0)};
  for (__uint128_t value : array) {
    LL_UInt128 back = cpp::bit_cast<LL_UInt128>(value);
    __uint128_t forth = cpp::bit_cast<__uint128_t>(back);
    EXPECT_TRUE(value == forth);
  }
}
#endif // LIBC_TYPES_HAS_INT128

#ifdef LIBC_TYPES_HAS_NATIVE_FLOAT128
TEST(LlvmLibcUIntClassTest, BitCastToFromNativeFloat128) {
  static_assert(cpp::is_trivially_copyable<LL_UInt128>::value);
  static_assert(sizeof(LL_UInt128) == sizeof(float128));
  const float128 array[] = {0, 0.1, 1};
  for (float128 value : array) {
    LL_UInt128 back = cpp::bit_cast<LL_UInt128>(value);
    float128 forth = cpp::bit_cast<float128>(back);
    EXPECT_TRUE(value == forth);
  }
}
#endif // LIBC_TYPES_HAS_NATIVE_FLOAT128

#ifdef LIBC_TYPES_HAS_FLOAT16
TEST(LlvmLibcUIntClassTest, BitCastToFromNativeFloat16) {
  static_assert(cpp::is_trivially_copyable<LL_UInt16>::value);
  static_assert(sizeof(LL_UInt16) == sizeof(float16));
  const float16 array[] = {
      static_cast<float16>(0.0),
      static_cast<float16>(0.1),
      static_cast<float16>(1.0),
  };
  for (float16 value : array) {
    LL_UInt16 back = cpp::bit_cast<LL_UInt16>(value);
    float16 forth = cpp::bit_cast<float16>(back);
    EXPECT_TRUE(value == forth);
  }
}
#endif // LIBC_TYPES_HAS_FLOAT16

TEST(LlvmLibcUIntClassTest, BasicInit) {
  LL_UInt128 half_val(12345);
  LL_UInt128 full_val({12345, 67890});
  ASSERT_TRUE(half_val != full_val);
}

TEST(LlvmLibcUIntClassTest, AdditionTests) {
  LL_UInt128 val1(12345);
  LL_UInt128 val2(54321);
  LL_UInt128 result1(66666);
  EXPECT_EQ(val1 + val2, result1);
  EXPECT_EQ((val1 + val2), (val2 + val1)); // addition is commutative

  // Test overflow
  LL_UInt128 val3({0xf000000000000001, 0});
  LL_UInt128 val4({0x100000000000000f, 0});
  LL_UInt128 result2({0x10, 0x1});
  EXPECT_EQ(val3 + val4, result2);
  EXPECT_EQ(val3 + val4, val4 + val3);

  // Test overflow
  LL_UInt128 val5({0x0123456789abcdef, 0xfedcba9876543210});
  LL_UInt128 val6({0x1111222233334444, 0xaaaabbbbccccdddd});
  LL_UInt128 result3({0x12346789bcdf1233, 0xa987765443210fed});
  EXPECT_EQ(val5 + val6, result3);
  EXPECT_EQ(val5 + val6, val6 + val5);

  // Test 192-bit addition
  LL_UInt192 val7({0x0123456789abcdef, 0xfedcba9876543210, 0xfedcba9889abcdef});
  LL_UInt192 val8({0x1111222233334444, 0xaaaabbbbccccdddd, 0xeeeeffffeeeeffff});
  LL_UInt192 result4(
      {0x12346789bcdf1233, 0xa987765443210fed, 0xedcbba98789acdef});
  EXPECT_EQ(val7 + val8, result4);
  EXPECT_EQ(val7 + val8, val8 + val7);

  // Test 256-bit addition
  LL_UInt256 val9({0x1f1e1d1c1b1a1918, 0xf1f2f3f4f5f6f7f8, 0x0123456789abcdef,
                   0xfedcba9876543210});
  LL_UInt256 val10({0x1111222233334444, 0xaaaabbbbccccdddd, 0x1111222233334444,
                    0xaaaabbbbccccdddd});
  LL_UInt256 result5({0x302f3f3e4e4d5d5c, 0x9c9dafb0c2c3d5d5,
                      0x12346789bcdf1234, 0xa987765443210fed});
  EXPECT_EQ(val9 + val10, result5);
  EXPECT_EQ(val9 + val10, val10 + val9);
}

TEST(LlvmLibcUIntClassTest, SubtractionTests) {
  LL_UInt128 val1(12345);
  LL_UInt128 val2(54321);
  LL_UInt128 result1({0xffffffffffff5c08, 0xffffffffffffffff});
  LL_UInt128 result2(0xa3f8);
  EXPECT_EQ(val1 - val2, result1);
  EXPECT_EQ(val1, val2 + result1);
  EXPECT_EQ(val2 - val1, result2);
  EXPECT_EQ(val2, val1 + result2);

  LL_UInt128 val3({0xf000000000000001, 0});
  LL_UInt128 val4({0x100000000000000f, 0});
  LL_UInt128 result3(0xdffffffffffffff2);
  LL_UInt128 result4({0x200000000000000e, 0xffffffffffffffff});
  EXPECT_EQ(val3 - val4, result3);
  EXPECT_EQ(val3, val4 + result3);
  EXPECT_EQ(val4 - val3, result4);
  EXPECT_EQ(val4, val3 + result4);

  LL_UInt128 val5({0x0123456789abcdef, 0xfedcba9876543210});
  LL_UInt128 val6({0x1111222233334444, 0xaaaabbbbccccdddd});
  LL_UInt128 result5({0xf0122345567889ab, 0x5431fedca9875432});
  LL_UInt128 result6({0x0feddcbaa9877655, 0xabce01235678abcd});
  EXPECT_EQ(val5 - val6, result5);
  EXPECT_EQ(val5, val6 + result5);
  EXPECT_EQ(val6 - val5, result6);
  EXPECT_EQ(val6, val5 + result6);
}

TEST(LlvmLibcUIntClassTest, MultiplicationTests) {
  LL_UInt128 val1({5, 0});
  LL_UInt128 val2({10, 0});
  LL_UInt128 result1({50, 0});
  EXPECT_EQ((val1 * val2), result1);
  EXPECT_EQ((val1 * val2), (val2 * val1)); // multiplication is commutative

  // Check that the multiplication works accross the whole number
  LL_UInt128 val3({0xf, 0});
  LL_UInt128 val4({0x1111111111111111, 0x1111111111111111});
  LL_UInt128 result2({0xffffffffffffffff, 0xffffffffffffffff});
  EXPECT_EQ((val3 * val4), result2);
  EXPECT_EQ((val3 * val4), (val4 * val3));

  // Check that multiplication doesn't reorder the bits.
  LL_UInt128 val5({2, 0});
  LL_UInt128 val6({0x1357024675316420, 0x0123456776543210});
  LL_UInt128 result3({0x26ae048cea62c840, 0x02468aceeca86420});

  EXPECT_EQ((val5 * val6), result3);
  EXPECT_EQ((val5 * val6), (val6 * val5));

  // Make sure that multiplication handles overflow correctly.
  LL_UInt128 val7(2);
  LL_UInt128 val8({0x8000800080008000, 0x8000800080008000});
  LL_UInt128 result4({0x0001000100010000, 0x0001000100010001});
  EXPECT_EQ((val7 * val8), result4);
  EXPECT_EQ((val7 * val8), (val8 * val7));

  // val9 is the 128 bit mantissa of 1e60 as a float, val10 is the mantissa for
  // 1e-60. They almost cancel on the high bits, but the result we're looking
  // for is just the low bits. The full result would be
  // 0x7fffffffffffffffffffffffffffffff3a4f32d17f40d08f917cf11d1e039c50
  LL_UInt128 val9({0x01D762422C946590, 0x9F4F2726179A2245});
  LL_UInt128 val10({0x3792F412CB06794D, 0xCDB02555653131B6});
  LL_UInt128 result5({0x917cf11d1e039c50, 0x3a4f32d17f40d08f});
  EXPECT_EQ((val9 * val10), result5);
  EXPECT_EQ((val9 * val10), (val10 * val9));

  // Test 192-bit multiplication
  LL_UInt192 val11(
      {0xffffffffffffffff, 0x01D762422C946590, 0x9F4F2726179A2245});
  LL_UInt192 val12(
      {0xffffffffffffffff, 0x3792F412CB06794D, 0xCDB02555653131B6});

  LL_UInt192 result6(
      {0x0000000000000001, 0xc695a9ab08652121, 0x5de7faf698d32732});
  EXPECT_EQ((val11 * val12), result6);
  EXPECT_EQ((val11 * val12), (val12 * val11));

  LL_UInt256 val13({0xffffffffffffffff, 0x01D762422C946590, 0x9F4F2726179A2245,
                    0xffffffffffffffff});
  LL_UInt256 val14({0xffffffffffffffff, 0xffffffffffffffff, 0x3792F412CB06794D,
                    0xCDB02555653131B6});
  LL_UInt256 result7({0x0000000000000001, 0xfe289dbdd36b9a6f,
                      0x291de4c71d5f646c, 0xfd37221cb06d4978});
  EXPECT_EQ((val13 * val14), result7);
  EXPECT_EQ((val13 * val14), (val14 * val13));
}

TEST(LlvmLibcUIntClassTest, DivisionTests) {
  LL_UInt128 val1({10, 0});
  LL_UInt128 val2({5, 0});
  LL_UInt128 result1({2, 0});
  EXPECT_EQ((val1 / val2), result1);
  EXPECT_EQ((val1 / result1), val2);

  // Check that the division works accross the whole number
  LL_UInt128 val3({0xffffffffffffffff, 0xffffffffffffffff});
  LL_UInt128 val4({0xf, 0});
  LL_UInt128 result2({0x1111111111111111, 0x1111111111111111});
  EXPECT_EQ((val3 / val4), result2);
  EXPECT_EQ((val3 / result2), val4);

  // Check that division doesn't reorder the bits.
  LL_UInt128 val5({0x26ae048cea62c840, 0x02468aceeca86420});
  LL_UInt128 val6({2, 0});
  LL_UInt128 result3({0x1357024675316420, 0x0123456776543210});
  EXPECT_EQ((val5 / val6), result3);
  EXPECT_EQ((val5 / result3), val6);

  // Make sure that division handles inexact results correctly.
  LL_UInt128 val7({1001, 0});
  LL_UInt128 val8({10, 0});
  LL_UInt128 result4({100, 0});
  EXPECT_EQ((val7 / val8), result4);
  EXPECT_EQ((val7 / result4), val8);

  // Make sure that division handles divisors of one correctly.
  LL_UInt128 val9({0x1234567812345678, 0x9abcdef09abcdef0});
  LL_UInt128 val10({1, 0});
  LL_UInt128 result5({0x1234567812345678, 0x9abcdef09abcdef0});
  EXPECT_EQ((val9 / val10), result5);
  EXPECT_EQ((val9 / result5), val10);

  // Make sure that division handles results of slightly more than 1 correctly.
  LL_UInt128 val11({1050, 0});
  LL_UInt128 val12({1030, 0});
  LL_UInt128 result6({1, 0});
  EXPECT_EQ((val11 / val12), result6);

  // Make sure that division handles dividing by zero correctly.
  LL_UInt128 val13({1234, 0});
  LL_UInt128 val14({0, 0});
  EXPECT_FALSE(val13.div(val14).has_value());
}

TEST(LlvmLibcUIntClassTest, ModuloTests) {
  LL_UInt128 val1({10, 0});
  LL_UInt128 val2({5, 0});
  LL_UInt128 result1({0, 0});
  EXPECT_EQ((val1 % val2), result1);

  LL_UInt128 val3({101, 0});
  LL_UInt128 val4({10, 0});
  LL_UInt128 result2({1, 0});
  EXPECT_EQ((val3 % val4), result2);

  LL_UInt128 val5({10000001, 0});
  LL_UInt128 val6({10, 0});
  LL_UInt128 result3({1, 0});
  EXPECT_EQ((val5 % val6), result3);

  LL_UInt128 val7({12345, 10});
  LL_UInt128 val8({0, 1});
  LL_UInt128 result4({12345, 0});
  EXPECT_EQ((val7 % val8), result4);

  LL_UInt128 val9({12345, 10});
  LL_UInt128 val10({0, 11});
  LL_UInt128 result5({12345, 10});
  EXPECT_EQ((val9 % val10), result5);

  LL_UInt128 val11({10, 10});
  LL_UInt128 val12({10, 10});
  LL_UInt128 result6({0, 0});
  EXPECT_EQ((val11 % val12), result6);

  LL_UInt128 val13({12345, 0});
  LL_UInt128 val14({1, 0});
  LL_UInt128 result7({0, 0});
  EXPECT_EQ((val13 % val14), result7);

  LL_UInt128 val15({0xffffffffffffffff, 0xffffffffffffffff});
  LL_UInt128 val16({0x1111111111111111, 0x111111111111111});
  LL_UInt128 result8({0xf, 0});
  EXPECT_EQ((val15 % val16), result8);

  LL_UInt128 val17({5076944270305263619, 54210108624}); // (10 ^ 30) + 3
  LL_UInt128 val18({10, 0});
  LL_UInt128 result9({3, 0});
  EXPECT_EQ((val17 % val18), result9);
}

TEST(LlvmLibcUIntClassTest, PowerTests) {
  LL_UInt128 val1({10, 0});
  val1.pow_n(30);
  LL_UInt128 result1({5076944270305263616, 54210108624}); // (10 ^ 30)
  EXPECT_EQ(val1, result1);

  LL_UInt128 val2({1, 0});
  val2.pow_n(10);
  LL_UInt128 result2({1, 0});
  EXPECT_EQ(val2, result2);

  LL_UInt128 val3({0, 0});
  val3.pow_n(10);
  LL_UInt128 result3({0, 0});
  EXPECT_EQ(val3, result3);

  LL_UInt128 val4({10, 0});
  val4.pow_n(0);
  LL_UInt128 result4({1, 0});
  EXPECT_EQ(val4, result4);

  // Test zero to the zero. Currently it returns 1, since that's the easiest
  // result.
  LL_UInt128 val5({0, 0});
  val5.pow_n(0);
  LL_UInt128 result5({1, 0});
  EXPECT_EQ(val5, result5);

  // Test a number that overflows. 100 ^ 20 is larger than 2 ^ 128.
  LL_UInt128 val6({100, 0});
  val6.pow_n(20);
  LL_UInt128 result6({0xb9f5610000000000, 0x6329f1c35ca4bfab});
  EXPECT_EQ(val6, result6);

  // Test that both halves of the number are being used.
  LL_UInt128 val7({1, 1});
  val7.pow_n(2);
  LL_UInt128 result7({1, 2});
  EXPECT_EQ(val7, result7);

  LL_UInt128 val_pow_two;
  LL_UInt128 result_pow_two;
  for (size_t i = 0; i < 128; ++i) {
    val_pow_two = 2;
    val_pow_two.pow_n(i);
    result_pow_two = 1;
    result_pow_two = result_pow_two << i;
    EXPECT_EQ(val_pow_two, result_pow_two);
  }
}

TEST(LlvmLibcUIntClassTest, ShiftLeftTests) {
  LL_UInt128 val1(0x0123456789abcdef);
  LL_UInt128 result1(0x123456789abcdef0);
  EXPECT_EQ((val1 << 4), result1);

  LL_UInt128 val2({0x13579bdf02468ace, 0x123456789abcdef0});
  LL_UInt128 result2({0x02468ace00000000, 0x9abcdef013579bdf});
  EXPECT_EQ((val2 << 32), result2);
  LL_UInt128 val22 = val2;
  val22 <<= 32;
  EXPECT_EQ(val22, result2);

  LL_UInt128 result3({0, 0x13579bdf02468ace});
  EXPECT_EQ((val2 << 64), result3);

  LL_UInt128 result4({0, 0x02468ace00000000});
  EXPECT_EQ((val2 << 96), result4);

  LL_UInt128 result5({0, 0x2468ace000000000});
  EXPECT_EQ((val2 << 100), result5);

  LL_UInt192 val3({1, 0, 0});
  LL_UInt192 result7({0, 1, 0});
  EXPECT_EQ((val3 << 64), result7);
}

TEST(LlvmLibcUIntClassTest, ShiftRightTests) {
  LL_UInt128 val1(0x0123456789abcdef);
  LL_UInt128 result1(0x00123456789abcde);
  EXPECT_EQ((val1 >> 4), result1);

  LL_UInt128 val2({0x13579bdf02468ace, 0x123456789abcdef0});
  LL_UInt128 result2({0x9abcdef013579bdf, 0x0000000012345678});
  EXPECT_EQ((val2 >> 32), result2);
  LL_UInt128 val22 = val2;
  val22 >>= 32;
  EXPECT_EQ(val22, result2);

  LL_UInt128 result3({0x123456789abcdef0, 0});
  EXPECT_EQ((val2 >> 64), result3);

  LL_UInt128 result4({0x0000000012345678, 0});
  EXPECT_EQ((val2 >> 96), result4);

  LL_UInt128 result5({0x0000000001234567, 0});
  EXPECT_EQ((val2 >> 100), result5);

  LL_UInt128 v1({0x1111222233334444, 0xaaaabbbbccccdddd});
  LL_UInt128 r1({0xaaaabbbbccccdddd, 0});
  EXPECT_EQ((v1 >> 64), r1);

  LL_UInt192 v2({0x1111222233334444, 0x5555666677778888, 0xaaaabbbbccccdddd});
  LL_UInt192 r2({0x5555666677778888, 0xaaaabbbbccccdddd, 0});
  LL_UInt192 r3({0xaaaabbbbccccdddd, 0, 0});
  EXPECT_EQ((v2 >> 64), r2);
  EXPECT_EQ((v2 >> 128), r3);
  EXPECT_EQ((r2 >> 64), r3);

  LL_UInt192 val3({0, 0, 1});
  LL_UInt192 result7({0, 1, 0});
  EXPECT_EQ((val3 >> 64), result7);
}

TEST(LlvmLibcUIntClassTest, AndTests) {
  LL_UInt128 base({0xffff00000000ffff, 0xffffffff00000000});
  LL_UInt128 val128({0xf0f0f0f00f0f0f0f, 0xff00ff0000ff00ff});
  uint64_t val64 = 0xf0f0f0f00f0f0f0f;
  int val32 = 0x0f0f0f0f;
  LL_UInt128 result128({0xf0f0000000000f0f, 0xff00ff0000000000});
  LL_UInt128 result64(0xf0f0000000000f0f);
  LL_UInt128 result32(0x00000f0f);
  EXPECT_EQ((base & val128), result128);
  EXPECT_EQ((base & val64), result64);
  EXPECT_EQ((base & val32), result32);
}

TEST(LlvmLibcUIntClassTest, OrTests) {
  LL_UInt128 base({0xffff00000000ffff, 0xffffffff00000000});
  LL_UInt128 val128({0xf0f0f0f00f0f0f0f, 0xff00ff0000ff00ff});
  uint64_t val64 = 0xf0f0f0f00f0f0f0f;
  int val32 = 0x0f0f0f0f;
  LL_UInt128 result128({0xfffff0f00f0fffff, 0xffffffff00ff00ff});
  LL_UInt128 result64({0xfffff0f00f0fffff, 0xffffffff00000000});
  LL_UInt128 result32({0xffff00000f0fffff, 0xffffffff00000000});
  EXPECT_EQ((base | val128), result128);
  EXPECT_EQ((base | val64), result64);
  EXPECT_EQ((base | val32), result32);
}

TEST(LlvmLibcUIntClassTest, CompoundAssignments) {
  LL_UInt128 x({0xffff00000000ffff, 0xffffffff00000000});
  LL_UInt128 b({0xf0f0f0f00f0f0f0f, 0xff00ff0000ff00ff});

  LL_UInt128 a = x;
  a |= b;
  LL_UInt128 or_result({0xfffff0f00f0fffff, 0xffffffff00ff00ff});
  EXPECT_EQ(a, or_result);

  a = x;
  a &= b;
  LL_UInt128 and_result({0xf0f0000000000f0f, 0xff00ff0000000000});
  EXPECT_EQ(a, and_result);

  a = x;
  a ^= b;
  LL_UInt128 xor_result({0x0f0ff0f00f0ff0f0, 0x00ff00ff00ff00ff});
  EXPECT_EQ(a, xor_result);

  a = LL_UInt128(uint64_t(0x0123456789abcdef));
  LL_UInt128 shift_left_result(uint64_t(0x123456789abcdef0));
  a <<= 4;
  EXPECT_EQ(a, shift_left_result);

  a = LL_UInt128(uint64_t(0x123456789abcdef1));
  LL_UInt128 shift_right_result(uint64_t(0x0123456789abcdef));
  a >>= 4;
  EXPECT_EQ(a, shift_right_result);

  a = LL_UInt128({0xf000000000000001, 0});
  b = LL_UInt128({0x100000000000000f, 0});
  LL_UInt128 add_result({0x10, 0x1});
  a += b;
  EXPECT_EQ(a, add_result);

  a = LL_UInt128({0xf, 0});
  b = LL_UInt128({0x1111111111111111, 0x1111111111111111});
  LL_UInt128 mul_result({0xffffffffffffffff, 0xffffffffffffffff});
  a *= b;
  EXPECT_EQ(a, mul_result);
}

TEST(LlvmLibcUIntClassTest, UnaryPredecrement) {
  LL_UInt128 a = LL_UInt128({0x1111111111111111, 0x1111111111111111});
  ++a;
  EXPECT_EQ(a, LL_UInt128({0x1111111111111112, 0x1111111111111111}));

  a = LL_UInt128({0xffffffffffffffff, 0x0});
  ++a;
  EXPECT_EQ(a, LL_UInt128({0x0, 0x1}));

  a = LL_UInt128({0xffffffffffffffff, 0xffffffffffffffff});
  ++a;
  EXPECT_EQ(a, LL_UInt128({0x0, 0x0}));
}

TEST(LlvmLibcUIntClassTest, EqualsTests) {
  LL_UInt128 a1({0xffffffff00000000, 0xffff00000000ffff});
  LL_UInt128 a2({0xffffffff00000000, 0xffff00000000ffff});
  LL_UInt128 b({0xff00ff0000ff00ff, 0xf0f0f0f00f0f0f0f});
  LL_UInt128 a_reversed({0xffff00000000ffff, 0xffffffff00000000});
  LL_UInt128 a_upper(0xffff00000000ffff);
  LL_UInt128 a_lower(0xffffffff00000000);
  ASSERT_TRUE(a1 == a1);
  ASSERT_TRUE(a1 == a2);
  ASSERT_FALSE(a1 == b);
  ASSERT_FALSE(a1 == a_reversed);
  ASSERT_FALSE(a1 == a_lower);
  ASSERT_FALSE(a1 == a_upper);
  ASSERT_TRUE(a_lower != a_upper);
}

TEST(LlvmLibcUIntClassTest, ComparisonTests) {
  LL_UInt128 a({0xffffffff00000000, 0xffff00000000ffff});
  LL_UInt128 b({0xff00ff0000ff00ff, 0xf0f0f0f00f0f0f0f});
  EXPECT_GT(a, b);
  EXPECT_GE(a, b);
  EXPECT_LT(b, a);
  EXPECT_LE(b, a);

  LL_UInt128 x(0xffffffff00000000);
  LL_UInt128 y(0x00000000ffffffff);
  EXPECT_GT(x, y);
  EXPECT_GE(x, y);
  EXPECT_LT(y, x);
  EXPECT_LE(y, x);

  EXPECT_LE(a, a);
  EXPECT_GE(a, a);
}

TEST(LlvmLibcUIntClassTest, FullMulTests) {
  LL_UInt128 a({0xffffffffffffffffULL, 0xffffffffffffffffULL});
  LL_UInt128 b({0xfedcba9876543210ULL, 0xfefdfcfbfaf9f8f7ULL});
  LL_UInt256 r({0x0123456789abcdf0ULL, 0x0102030405060708ULL,
                0xfedcba987654320fULL, 0xfefdfcfbfaf9f8f7ULL});
  LL_UInt128 r_hi({0xfedcba987654320eULL, 0xfefdfcfbfaf9f8f7ULL});

  EXPECT_EQ(a.ful_mul(b), r);
  EXPECT_EQ(a.quick_mul_hi(b), r_hi);

  LL_UInt192 c(
      {0x7766554433221101ULL, 0xffeeddccbbaa9988ULL, 0x1f2f3f4f5f6f7f8fULL});
  LL_UInt320 rr({0x8899aabbccddeeffULL, 0x0011223344556677ULL,
                 0x583715f4d3b29171ULL, 0xffeeddccbbaa9988ULL,
                 0x1f2f3f4f5f6f7f8fULL});

  EXPECT_EQ(a.ful_mul(c), rr);
  EXPECT_EQ(a.ful_mul(c), c.ful_mul(a));
}

#define TEST_QUICK_MUL_HI(Bits, Error)                                         \
  do {                                                                         \
    LL_UInt##Bits a = ~LL_UInt##Bits(0);                                       \
    LL_UInt##Bits hi = a.quick_mul_hi(a);                                      \
    LL_UInt##Bits trunc = static_cast<LL_UInt##Bits>(a.ful_mul(a) >> Bits);    \
    uint64_t overflow = trunc.sub_overflow(hi);                                \
    EXPECT_EQ(overflow, uint64_t(0));                                          \
    EXPECT_LE(uint64_t(trunc), uint64_t(Error));                               \
  } while (0)

TEST(LlvmLibcUIntClassTest, QuickMulHiTests) {
  TEST_QUICK_MUL_HI(64, 1);
  TEST_QUICK_MUL_HI(128, 1);
  TEST_QUICK_MUL_HI(192, 2);
  TEST_QUICK_MUL_HI(256, 3);
  TEST_QUICK_MUL_HI(512, 7);
}

TEST(LlvmLibcUIntClassTest, ConstexprInitTests) {
  constexpr LL_UInt128 add = LL_UInt128(1) + LL_UInt128(2);
  ASSERT_EQ(add, LL_UInt128(3));
  constexpr LL_UInt128 sub = LL_UInt128(5) - LL_UInt128(4);
  ASSERT_EQ(sub, LL_UInt128(1));
}

#define TEST_QUICK_DIV_UINT32_POW2(x, e)                                       \
  do {                                                                         \
    LL_UInt320 y({0x8899aabbccddeeffULL, 0x0011223344556677ULL,                \
                  0x583715f4d3b29171ULL, 0xffeeddccbbaa9988ULL,                \
                  0x1f2f3f4f5f6f7f8fULL});                                     \
    LL_UInt320 d = LL_UInt320(x);                                              \
    d <<= e;                                                                   \
    LL_UInt320 q1 = y / d;                                                     \
    LL_UInt320 r1 = y % d;                                                     \
    LL_UInt320 r2 = *y.div_uint_half_times_pow_2(x, e);                        \
    EXPECT_EQ(q1, y);                                                          \
    EXPECT_EQ(r1, r2);                                                         \
  } while (0)

TEST(LlvmLibcUIntClassTest, DivUInt32TimesPow2Tests) {
  for (size_t i = 0; i < 320; i += 32) {
    TEST_QUICK_DIV_UINT32_POW2(1, i);
    TEST_QUICK_DIV_UINT32_POW2(13151719, i);
  }

  TEST_QUICK_DIV_UINT32_POW2(1, 75);
  TEST_QUICK_DIV_UINT32_POW2(1, 101);

  TEST_QUICK_DIV_UINT32_POW2(1000000000, 75);
  TEST_QUICK_DIV_UINT32_POW2(1000000000, 101);
}

TEST(LlvmLibcUIntClassTest, ComparisonInt128Tests) {
  LL_Int128 a(123);
  LL_Int128 b(0);
  LL_Int128 c(-1);

  ASSERT_TRUE(a == a);
  ASSERT_TRUE(b == b);
  ASSERT_TRUE(c == c);

  ASSERT_TRUE(a != b);
  ASSERT_TRUE(a != c);
  ASSERT_TRUE(b != a);
  ASSERT_TRUE(b != c);
  ASSERT_TRUE(c != a);
  ASSERT_TRUE(c != b);

  ASSERT_TRUE(a > b);
  ASSERT_TRUE(a >= b);
  ASSERT_TRUE(a > c);
  ASSERT_TRUE(a >= c);
  ASSERT_TRUE(b > c);
  ASSERT_TRUE(b >= c);

  ASSERT_TRUE(b < a);
  ASSERT_TRUE(b <= a);
  ASSERT_TRUE(c < a);
  ASSERT_TRUE(c <= a);
  ASSERT_TRUE(c < b);
  ASSERT_TRUE(c <= b);
}

TEST(LlvmLibcUIntClassTest, BasicArithmeticInt128Tests) {
  LL_Int128 a(123);
  LL_Int128 b(0);
  LL_Int128 c(-3);

  ASSERT_EQ(a * a, LL_Int128(123 * 123));
  ASSERT_EQ(a * c, LL_Int128(-369));
  ASSERT_EQ(c * a, LL_Int128(-369));
  ASSERT_EQ(c * c, LL_Int128(9));
  ASSERT_EQ(a * b, b);
  ASSERT_EQ(b * a, b);
  ASSERT_EQ(b * c, b);
  ASSERT_EQ(c * b, b);
}

#ifdef LIBC_TYPES_HAS_INT128

TEST(LlvmLibcUIntClassTest, ConstructorFromUInt128Tests) {
  __uint128_t a = (__uint128_t(123) << 64) + 1;
  __int128_t b = -static_cast<__int128_t>(a);
  LL_Int128 c(a);
  LL_Int128 d(b);

  LL_Int192 e(a);
  LL_Int192 f(b);

  ASSERT_EQ(static_cast<int>(c), 1);
  ASSERT_EQ(static_cast<int>(c >> 64), 123);
  ASSERT_EQ(static_cast<uint64_t>(d), static_cast<uint64_t>(b));
  ASSERT_EQ(static_cast<uint64_t>(d >> 64), static_cast<uint64_t>(b >> 64));
  ASSERT_EQ(c + d, LL_Int128(a + static_cast<__uint128_t>(b)));

  ASSERT_EQ(static_cast<int>(e), 1);
  ASSERT_EQ(static_cast<int>(e >> 64), 123);
  ASSERT_EQ(static_cast<uint64_t>(f), static_cast<uint64_t>(b));
  ASSERT_EQ(static_cast<uint64_t>(f >> 64), static_cast<uint64_t>(b >> 64));
  ASSERT_EQ(LL_UInt192(e + f), LL_UInt192(a + static_cast<__uint128_t>(b)));
}

TEST(LlvmLibcUIntClassTest, WordTypeUInt128Tests) {
  using LL_UInt256_128 = BigInt<256, false, __uint128_t>;
  using LL_UInt128_128 = BigInt<128, false, __uint128_t>;

  LL_UInt256_128 a(1);

  ASSERT_EQ(static_cast<int>(a), 1);
  a = (a << 128) + 2;
  ASSERT_EQ(static_cast<int>(a), 2);
  ASSERT_EQ(static_cast<uint64_t>(a), uint64_t(2));
  a = (a << 32) + 3;
  ASSERT_EQ(static_cast<int>(a), 3);
  ASSERT_EQ(static_cast<uint64_t>(a), uint64_t(0x2'0000'0003));
  ASSERT_EQ(static_cast<int>(a >> 32), 2);
  ASSERT_EQ(static_cast<int>(a >> (128 + 32)), 1);

  LL_UInt128_128 b(__uint128_t(1) << 127);
  LL_UInt128_128 c(b);
  a = b.ful_mul(c);

  ASSERT_EQ(static_cast<int>(a >> 254), 1);

  LL_UInt256_128 d = LL_UInt256_128(123) << 4;
  ASSERT_EQ(static_cast<int>(d), 123 << 4);
  LL_UInt256_128 e = a / d;
  LL_UInt256_128 f = a % d;
  LL_UInt256_128 r = *a.div_uint_half_times_pow_2(123, 4);
  EXPECT_TRUE(e == a);
  EXPECT_TRUE(f == r);
}

#endif // LIBC_TYPES_HAS_INT128

TEST(LlvmLibcUIntClassTest, OtherWordTypeTests) {
  using LL_UInt96 = BigInt<96, false, uint32_t>;

  LL_UInt96 a(1);

  ASSERT_EQ(static_cast<int>(a), 1);
  a = (a << 32) + 2;
  ASSERT_EQ(static_cast<int>(a), 2);
  ASSERT_EQ(static_cast<uint64_t>(a), uint64_t(0x1'0000'0002));
  a = (a << 32) + 3;
  ASSERT_EQ(static_cast<int>(a), 3);
  ASSERT_EQ(static_cast<int>(a >> 32), 2);
  ASSERT_EQ(static_cast<int>(a >> 64), 1);
}

TEST(LlvmLibcUIntClassTest, OtherWordTypeCastTests) {
  using LL_UInt96 = BigInt<96, false, uint32_t>;

  LL_UInt96 a({123, 456, 789});

  ASSERT_EQ(static_cast<int>(a), 123);
  ASSERT_EQ(static_cast<int>(a >> 32), 456);
  ASSERT_EQ(static_cast<int>(a >> 64), 789);

  // Bigger word with more bits to smaller word with less bits.
  LL_UInt128 b(a);

  ASSERT_EQ(static_cast<int>(b), 123);
  ASSERT_EQ(static_cast<int>(b >> 32), 456);
  ASSERT_EQ(static_cast<int>(b >> 64), 789);
  ASSERT_EQ(static_cast<int>(b >> 96), 0);

  b = (b << 32) + 987;

  ASSERT_EQ(static_cast<int>(b), 987);
  ASSERT_EQ(static_cast<int>(b >> 32), 123);
  ASSERT_EQ(static_cast<int>(b >> 64), 456);
  ASSERT_EQ(static_cast<int>(b >> 96), 789);

  // Smaller word with less bits to bigger word with more bits.
  LL_UInt96 c(b);

  ASSERT_EQ(static_cast<int>(c), 987);
  ASSERT_EQ(static_cast<int>(c >> 32), 123);
  ASSERT_EQ(static_cast<int>(c >> 64), 456);

  // Smaller word with more bits to bigger word with less bits
  LL_UInt64 d(c);

  ASSERT_EQ(static_cast<int>(d), 987);
  ASSERT_EQ(static_cast<int>(d >> 32), 123);

  // Bigger word with less bits to smaller word with more bits

  LL_UInt96 e(d);

  ASSERT_EQ(static_cast<int>(e), 987);
  ASSERT_EQ(static_cast<int>(e >> 32), 123);

  e = (e << 32) + 654;

  ASSERT_EQ(static_cast<int>(e), 654);
  ASSERT_EQ(static_cast<int>(e >> 32), 987);
  ASSERT_EQ(static_cast<int>(e >> 64), 123);
}

TEST(LlvmLibcUIntClassTest, SignedOtherWordTypeCastTests) {
  using LL_Int64 = BigInt<64, true, uint64_t>;
  using LL_Int96 = BigInt<96, true, uint32_t>;

  LL_Int64 zero_64(0);
  LL_Int96 zero_96(0);
  LL_Int192 zero_192(0);

  LL_Int96 plus_a({0x1234, 0x5678, 0x9ABC});

  ASSERT_EQ(static_cast<int>(plus_a), 0x1234);
  ASSERT_EQ(static_cast<int>(plus_a >> 32), 0x5678);
  ASSERT_EQ(static_cast<int>(plus_a >> 64), 0x9ABC);

  LL_Int96 minus_a(-plus_a);

  // The reason that the numbers are inverted and not negated is that we're
  // using two's complement. To negate a two's complement number you flip the
  // bits and add 1, so minus_a is {~0x1234, ~0x5678, ~0x9ABC} + {1,0,0}.
  ASSERT_EQ(static_cast<int>(minus_a), (~0x1234) + 1);
  ASSERT_EQ(static_cast<int>(minus_a >> 32), ~0x5678);
  ASSERT_EQ(static_cast<int>(minus_a >> 64), ~0x9ABC);

  ASSERT_TRUE(plus_a + minus_a == zero_96);

  // 192 so there's an extra block to get sign extended to
  LL_Int192 bigger_plus_a(plus_a);

  ASSERT_EQ(static_cast<int>(bigger_plus_a), 0x1234);
  ASSERT_EQ(static_cast<int>(bigger_plus_a >> 32), 0x5678);
  ASSERT_EQ(static_cast<int>(bigger_plus_a >> 64), 0x9ABC);
  ASSERT_EQ(static_cast<int>(bigger_plus_a >> 96), 0);
  ASSERT_EQ(static_cast<int>(bigger_plus_a >> 128), 0);
  ASSERT_EQ(static_cast<int>(bigger_plus_a >> 160), 0);

  LL_Int192 bigger_minus_a(minus_a);

  ASSERT_EQ(static_cast<int>(bigger_minus_a), (~0x1234) + 1);
  ASSERT_EQ(static_cast<int>(bigger_minus_a >> 32), ~0x5678);
  ASSERT_EQ(static_cast<int>(bigger_minus_a >> 64), ~0x9ABC);
  ASSERT_EQ(static_cast<int>(bigger_minus_a >> 96), ~0);
  ASSERT_EQ(static_cast<int>(bigger_minus_a >> 128), ~0);
  ASSERT_EQ(static_cast<int>(bigger_minus_a >> 160), ~0);

  ASSERT_TRUE(bigger_plus_a + bigger_minus_a == zero_192);

  LL_Int64 smaller_plus_a(plus_a);

  ASSERT_EQ(static_cast<int>(smaller_plus_a), 0x1234);
  ASSERT_EQ(static_cast<int>(smaller_plus_a >> 32), 0x5678);

  LL_Int64 smaller_minus_a(minus_a);

  ASSERT_EQ(static_cast<int>(smaller_minus_a), (~0x1234) + 1);
  ASSERT_EQ(static_cast<int>(smaller_minus_a >> 32), ~0x5678);

  ASSERT_TRUE(smaller_plus_a + smaller_minus_a == zero_64);

  // Also try going from bigger word size to smaller word size
  LL_Int96 smaller_back_plus_a(smaller_plus_a);

  ASSERT_EQ(static_cast<int>(smaller_back_plus_a), 0x1234);
  ASSERT_EQ(static_cast<int>(smaller_back_plus_a >> 32), 0x5678);
  ASSERT_EQ(static_cast<int>(smaller_back_plus_a >> 64), 0);

  LL_Int96 smaller_back_minus_a(smaller_minus_a);

  ASSERT_EQ(static_cast<int>(smaller_back_minus_a), (~0x1234) + 1);
  ASSERT_EQ(static_cast<int>(smaller_back_minus_a >> 32), ~0x5678);
  ASSERT_EQ(static_cast<int>(smaller_back_minus_a >> 64), ~0);

  ASSERT_TRUE(smaller_back_plus_a + smaller_back_minus_a == zero_96);

  LL_Int96 bigger_back_plus_a(bigger_plus_a);

  ASSERT_EQ(static_cast<int>(bigger_back_plus_a), 0x1234);
  ASSERT_EQ(static_cast<int>(bigger_back_plus_a >> 32), 0x5678);
  ASSERT_EQ(static_cast<int>(bigger_back_plus_a >> 64), 0x9ABC);

  LL_Int96 bigger_back_minus_a(bigger_minus_a);

  ASSERT_EQ(static_cast<int>(bigger_back_minus_a), (~0x1234) + 1);
  ASSERT_EQ(static_cast<int>(bigger_back_minus_a >> 32), ~0x5678);
  ASSERT_EQ(static_cast<int>(bigger_back_minus_a >> 64), ~0x9ABC);

  ASSERT_TRUE(bigger_back_plus_a + bigger_back_minus_a == zero_96);
}

TEST(LlvmLibcUIntClassTest, MixedSignednessOtherWordTypeCastTests) {
  using LL_UInt96 = BigInt<96, false, uint32_t>;
  LL_UInt96 x = -123;
  // ensure that -123 gets extended, even though the input type is signed while
  // the BigInt is unsigned.
  ASSERT_EQ(int64_t(x), int64_t(-123));
}

template <typename T> void check_truncated_mul_matches_full(T a, T b) {
  T truncated = a * b;
  T from_full = T(a.ful_mul(b));
  EXPECT_TRUE(truncated == from_full);
  EXPECT_TRUE((b * a) == from_full);
}

TEST(LlvmLibcUIntClassTest, TruncatedMulMatchesFullMul) {
  // Compile-time constexpr checks across WORD_COUNT = 1, 2, 3, 4.
  static_assert(LL_UInt64(0xFFFF'FFFF'FFFF'FFFFULL) *
                    LL_UInt64(0xFFFF'FFFF'FFFF'FFFFULL) ==
                LL_UInt64(1ULL));
  static_assert(LL_UInt128({0xFFFF'FFFF'FFFF'FFFFULL, 0ULL}) *
                    LL_UInt128({0xFFFF'FFFF'FFFF'FFFFULL, 0ULL}) ==
                LL_UInt128({1ULL, 0xFFFF'FFFF'FFFF'FFFEULL}));
  static_assert(
      LL_Int128(-7) * LL_Int128(0xFFFF'FFFF'FFFF'FFFFULL) ==
      LL_Int128(LL_Int128(-7).ful_mul(LL_Int128(0xFFFF'FFFF'FFFF'FFFFULL))));
  static_assert(
      LL_UInt192({0xFFFF'FFFF'FFFF'FFFFULL, 0x8000'0000'0000'0001ULL,
                  0x1234'5678'9ABC'DEF0ULL}) *
          LL_UInt192({0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL,
                      0xFEDC'BA98'7654'3210ULL}) ==
      LL_UInt192(LL_UInt192({0xFFFF'FFFF'FFFF'FFFFULL, 0x8000'0000'0000'0001ULL,
                             0x1234'5678'9ABC'DEF0ULL})
                     .ful_mul(LL_UInt192({0xFFFF'FFFF'FFFF'FFFFULL,
                                          0xFFFF'FFFF'FFFF'FFFFULL,
                                          0xFEDC'BA98'7654'3210ULL}))));
  static_assert(
      LL_UInt256({0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL,
                  0x8000'0000'0000'0000ULL, 0x7FFF'FFFF'FFFF'FFFFULL}) *
          LL_UInt256({0xFFFF'FFFF'FFFF'FFFFULL, 0x0000'0000'FFFF'FFFFULL,
                      0xFFFF'FFFF'0000'0000ULL, 0x8000'0000'0000'0001ULL}) ==
      LL_UInt256(
          LL_UInt256({0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL,
                      0x8000'0000'0000'0000ULL, 0x7FFF'FFFF'FFFF'FFFFULL})
              .ful_mul(LL_UInt256(
                  {0xFFFF'FFFF'FFFF'FFFFULL, 0x0000'0000'FFFF'FFFFULL,
                   0xFFFF'FFFF'0000'0000ULL, 0x8000'0000'0000'0001ULL}))));

  static_assert(BigInt<16, false, uint16_t>({0xFFFFU}) *
                    BigInt<16, false, uint16_t>({0xFFFFU}) ==
                BigInt<16, false, uint16_t>({0x0001U}));
  static_assert(BigInt<32, false, uint16_t>({0xFFFFU, 0xFFFFU}) *
                    BigInt<32, false, uint16_t>({0xFFFFU, 0xFFFFU}) ==
                BigInt<32, false, uint16_t>({0x0001U, 0x0000U}));
  static_assert(BigInt<48, false, uint16_t>({0xFFFFU, 0xFFFFU, 0xFFFFU}) *
                    BigInt<48, false, uint16_t>({0xFFFFU, 0xFFFFU, 0xFFFFU}) ==
                BigInt<48, false, uint16_t>({0x0001U, 0x0000U, 0x0000U}));

#ifdef LIBC_TYPES_HAS_INT128
  // Two-word __uint128_t exercises the half-word mul2 fallback with maximal
  // low-word products and cross-limb carries even on 64-bit hosts.
  constexpr __uint128_t U128_MAX = ~__uint128_t(0);
  static_assert(BigInt<256, false, __uint128_t>({U128_MAX, 0}) *
                    BigInt<256, false, __uint128_t>({U128_MAX, 0}) ==
                BigInt<256, false, __uint128_t>({1, U128_MAX - 1}));
  static_assert(BigInt<256, false, __uint128_t>({U128_MAX, U128_MAX}) *
                    BigInt<256, false, __uint128_t>({U128_MAX, U128_MAX}) ==
                BigInt<256, false, __uint128_t>({1, 0}));
#endif // LIBC_TYPES_HAS_INT128

  // Boundary values triggering maximal half-word and cross-limb carries.
  constexpr uint64_t PATTERNS[] = {
      0ULL,
      1ULL,
      0xFFFF'FFFFULL,
      0x1'0000'0000ULL,
      0x7FFF'FFFF'FFFF'FFFFULL,
      0x8000'0000'0000'0000ULL,
      0x8000'0000'FFFF'FFFFULL,
      0xFFFF'FFFF'0000'0000ULL,
      0xFFFF'FFFF'FFFF'FFFEULL,
      0xFFFF'FFFF'FFFF'FFFFULL,
      0x0123'4567'89AB'CDEFULL,
      0xFEDC'BA98'7654'3210ULL,
  };
  constexpr size_t N_PAT = sizeof(PATTERNS) / sizeof(PATTERNS[0]);

  // WORD_COUNT == 2 (unsigned & signed 128-bit with uint64_t words).
  for (size_t i = 0; i < N_PAT; ++i) {
    for (size_t j = 0; j < N_PAT; ++j) {
      LL_UInt128 ua({PATTERNS[i], PATTERNS[(i + 3) % N_PAT]});
      LL_UInt128 ub({PATTERNS[j], PATTERNS[(j + 5) % N_PAT]});
      check_truncated_mul_matches_full(ua, ub);

      LL_Int128 ia({PATTERNS[i], PATTERNS[(i + 7) % N_PAT]});
      LL_Int128 ib({PATTERNS[j], PATTERNS[(j + 2) % N_PAT]});
      check_truncated_mul_matches_full(ia, ib);
    }
  }

  // WORD_COUNT == 3 (192-bit unsigned & signed, plus 96-bit uint32_t words).
  for (size_t i = 0; i < N_PAT; ++i) {
    LL_UInt192 a(
        {PATTERNS[i], PATTERNS[(i + 1) % N_PAT], PATTERNS[(i + 2) % N_PAT]});
    LL_UInt192 b({PATTERNS[(i + 4) % N_PAT], PATTERNS[(i + 5) % N_PAT],
                  PATTERNS[(i + 6) % N_PAT]});
    check_truncated_mul_matches_full(a, b);
    check_truncated_mul_matches_full(LL_Int192(a), LL_Int192(b));
    check_truncated_mul_matches_full(
        BigInt<96, false, uint32_t>({static_cast<uint32_t>(PATTERNS[i]),
                                     static_cast<uint32_t>(PATTERNS[i] >> 32),
                                     0xFFFF'FFFFU}),
        BigInt<96, false, uint32_t>(
            {0xFFFF'FFFFU, static_cast<uint32_t>(PATTERNS[(i + 3) % N_PAT]),
             0x8000'0001U}));
  }

  // WORD_COUNT == 4 (256-bit uint64_t words, 128-bit uint32_t words) and
  // WORD_COUNT == 8 (512-bit, above MUL_UNROLL_MAX_WORDS).
  for (size_t i = 0; i < N_PAT; ++i) {
    LL_UInt256 a256({PATTERNS[i], PATTERNS[(i + 1) % N_PAT],
                     PATTERNS[(i + 2) % N_PAT], PATTERNS[(i + 3) % N_PAT]});
    LL_UInt256 b256({PATTERNS[(i + 5) % N_PAT], PATTERNS[(i + 6) % N_PAT],
                     PATTERNS[(i + 7) % N_PAT], PATTERNS[(i + 8) % N_PAT]});
    check_truncated_mul_matches_full(a256, b256);
    check_truncated_mul_matches_full(Int<256>(a256), Int<256>(b256));
    check_truncated_mul_matches_full(
        BigInt<128, false, uint32_t>({static_cast<uint32_t>(PATTERNS[i]),
                                      static_cast<uint32_t>(PATTERNS[i] >> 32),
                                      0xFFFF'FFFFU, 0x8000'0000U}),
        BigInt<128, false, uint32_t>(
            {0xFFFF'FFFFU, 0xFFFF'FFFFU,
             static_cast<uint32_t>(PATTERNS[(i + 2) % N_PAT]), 0xFFFF'FFFEU}));

    LL_UInt512 a512({PATTERNS[i], PATTERNS[(i + 1) % N_PAT],
                     PATTERNS[(i + 2) % N_PAT], PATTERNS[(i + 3) % N_PAT],
                     PATTERNS[(i + 4) % N_PAT], PATTERNS[(i + 5) % N_PAT],
                     PATTERNS[(i + 6) % N_PAT], PATTERNS[(i + 7) % N_PAT]});
    LL_UInt512 b512({PATTERNS[(i + 8) % N_PAT], PATTERNS[(i + 9) % N_PAT],
                     PATTERNS[(i + 10) % N_PAT], PATTERNS[(i + 11) % N_PAT],
                     PATTERNS[i], PATTERNS[(i + 2) % N_PAT],
                     PATTERNS[(i + 4) % N_PAT], PATTERNS[(i + 6) % N_PAT]});
    check_truncated_mul_matches_full(a512, b512);
  }

#ifdef LIBC_TYPES_HAS_INT128
  // WORD_COUNT == 2 with __uint128_t words (unsigned & signed 256-bit).
  auto make_u128 = [](uint64_t hi, uint64_t lo) -> __uint128_t {
    return (static_cast<__uint128_t>(hi) << 64) | lo;
  };
  for (size_t i = 0; i < N_PAT; ++i) {
    __uint128_t a0 = make_u128(PATTERNS[i], PATTERNS[(i + 1) % N_PAT]);
    __uint128_t a1 =
        make_u128(PATTERNS[(i + 2) % N_PAT], PATTERNS[(i + 3) % N_PAT]);
    __uint128_t b0 =
        make_u128(PATTERNS[(i + 4) % N_PAT], PATTERNS[(i + 5) % N_PAT]);
    __uint128_t b1 =
        make_u128(PATTERNS[(i + 6) % N_PAT], PATTERNS[(i + 7) % N_PAT]);
    check_truncated_mul_matches_full(BigInt<256, false, __uint128_t>({a0, a1}),
                                     BigInt<256, false, __uint128_t>({b0, b1}));
    check_truncated_mul_matches_full(BigInt<256, true, __uint128_t>({a0, a1}),
                                     BigInt<256, true, __uint128_t>({b0, b1}));
  }
#endif // LIBC_TYPES_HAS_INT128
}

TEST(LlvmLibcUIntClassTest, IntegralConstructor) {
  // T_SIZE < WORD_SIZE (signed and unsigned, including bool)
  static_assert(BigInt<128, false, uint64_t>(false) ==
                BigInt<128, false, uint64_t>({0ULL, 0ULL}));
  static_assert(BigInt<128, false, uint64_t>(true) ==
                BigInt<128, false, uint64_t>({1ULL, 0ULL}));
  static_assert(BigInt<128, true, uint64_t>(int8_t(-1)) ==
                BigInt<128, true, uint64_t>({~0ULL, ~0ULL}));
  static_assert(BigInt<128, false, uint64_t>(int32_t(-5)) ==
                BigInt<128, false, uint64_t>({~0ULL - 4ULL, ~0ULL}));
  static_assert(BigInt<128, true, uint64_t>(int32_t(0)) ==
                BigInt<128, true, uint64_t>({0ULL, 0ULL}));

  // T_SIZE == WORD_SIZE (signed and unsigned)
  constexpr int64_t I64_MIN = cpp::numeric_limits<int64_t>::min();
  static_assert(BigInt<128, true, uint64_t>(I64_MIN) ==
                BigInt<128, true, uint64_t>({0x8000'0000'0000'0000ULL, ~0ULL}));
  static_assert(BigInt<128, true, uint64_t>(uint64_t(~0ULL)) ==
                BigInt<128, true, uint64_t>({~0ULL, 0ULL}));

  // T_SIZE > WORD_SIZE (narrower WordType, both extending and truncating)
  static_assert(BigInt<128, true, uint32_t>(I64_MIN) ==
                BigInt<128, true, uint32_t>({0U, 0x8000'0000U, ~0U, ~0U}));
  static_assert(BigInt<128, true, uint32_t>(int64_t(-0x1'0000'0000LL)) ==
                BigInt<128, true, uint32_t>({0U, ~0U, ~0U, ~0U}));
  static_assert(
      BigInt<128, false, uint32_t>(uint64_t(0x1234'5678'9ABC'DEF0ULL)) ==
      BigInt<128, false, uint32_t>({0x9ABC'DEF0U, 0x1234'5678U, 0U, 0U}));
  static_assert(BigInt<32, true, uint32_t>(int64_t(0x1234'5678'9ABC'DEF0LL)) ==
                BigInt<32, true, uint32_t>({0x9ABC'DEF0U}));
  static_assert(BigInt<64, false, uint16_t>(char32_t(0x0010'FFFFU)) ==
                BigInt<64, false, uint16_t>({0xFFFFU, 0x0010U, 0U, 0U}));

  // Runtime checks for mixed signed/unsigned 64 -> 128 widening products.
  constexpr int64_t SIGNED_VALS[] = {
      0, 1, -1, 42, -42, I64_MIN, cpp::numeric_limits<int64_t>::max()};
  constexpr uint64_t UNSIGNED_VALS[] = {0ULL, 1ULL, 0xFFFF'FFFFULL,
                                        0x8000'0000'0000'0000ULL, ~0ULL};
  for (int64_t sv : SIGNED_VALS) {
    BigInt<128, true, uint64_t> a64(sv);
    BigInt<128, true, uint32_t> a32(sv);
    EXPECT_EQ(a64[0], static_cast<uint64_t>(sv));
    EXPECT_EQ(a64[1], sv < 0 ? ~uint64_t(0) : uint64_t(0));
    EXPECT_EQ(a32[0], static_cast<uint32_t>(static_cast<uint64_t>(sv)));
    EXPECT_EQ(a32[1], static_cast<uint32_t>(static_cast<uint64_t>(sv) >> 32));
    EXPECT_EQ(a32[2], sv < 0 ? ~uint32_t(0) : uint32_t(0));
    EXPECT_EQ(a32[3], sv < 0 ? ~uint32_t(0) : uint32_t(0));
    for (uint64_t uv : UNSIGNED_VALS) {
      BigInt<128, true, uint64_t> b64(uv);
      BigInt<128, true, uint32_t> b32(uv);
      auto p64 = a64 * b64;
      auto p32 = a32 * b32;
      EXPECT_EQ(static_cast<uint64_t>(p64),
                static_cast<uint64_t>(p32[0]) |
                    (static_cast<uint64_t>(p32[1]) << 32));
      EXPECT_EQ(p64[1], static_cast<uint64_t>(p32[2]) |
                            (static_cast<uint64_t>(p32[3]) << 32));
    }
  }
}

TEST(LlvmLibcUIntClassTest, WideCarryNarrowWords) {
  static_assert(!multiword::Accumulator<uint8_t, 256>::WIDE_CARRY);
  static_assert(multiword::Accumulator<uint8_t, 257>::WIDE_CARRY);
  static_assert(!multiword::Accumulator<uint32_t, 1024>::WIDE_CARRY);
#ifdef LIBC_TYPES_HAS_INT64
  static_assert(!multiword::Accumulator<uint64_t, 1024>::WIDE_CARRY);
#endif // LIBC_TYPES_HAS_INT64

  // For a = 2^(8*N) - 1 (all 0xFF bytes), a^2 = 2^(16*N) - 2*2^(8*N) + 1:
  //   full[0] = 0x01, full[1..N-1] = 0x00,
  //   full[N] = 0xFE, full[N+1..2*N-1] = 0xFF.
  // For N >= 258, column carries exceed uint8_t::max() (255); for N = 520,
  // column carries exceed 512.
  auto check_all_ones_square = [](auto tag) {
    constexpr size_t N = decltype(tag)::value;
    cpp::array<uint8_t, N> a{};
    for (uint8_t &v : a)
      v = 0xFF;

    cpp::array<uint8_t, 2 * N> full{};
    EXPECT_EQ(multiword::multiply_with_carry(full, a, a), uint8_t(0));
    EXPECT_EQ(full[0], uint8_t(0x01));
    for (size_t i = 1; i < N; ++i)
      EXPECT_EQ(full[i], uint8_t(0x00));
    EXPECT_EQ(full[N], uint8_t(0xFE));
    for (size_t i = N + 1; i < 2 * N; ++i)
      EXPECT_EQ(full[i], uint8_t(0xFF));

    auto lo = multiword::multiply_lo(a, a);
    EXPECT_EQ(lo[0], uint8_t(0x01));
    for (size_t i = 1; i < N; ++i)
      EXPECT_EQ(lo[i], uint8_t(0x00));

    cpp::array<uint8_t, N> qhi{};
    multiword::quick_mul_hi(qhi, a, a);
    cpp::array<uint8_t, N> diff{};
    for (size_t i = 0; i < N; ++i)
      diff[i] = full[N + i];
    // Verify 0 <= exact_hi - qhi <= N - 1.
    EXPECT_EQ(multiword::sub_with_borrow(diff, qhi), uint8_t(0));
    size_t err =
        static_cast<size_t>(diff[0]) | (static_cast<size_t>(diff[1]) << 8);
    EXPECT_LE(err, N - 1);
    for (size_t i = 2; i < N; ++i)
      EXPECT_EQ(diff[i], uint8_t(0));
  };

  check_all_ones_square(cpp::integral_constant<size_t, 257>{});
  check_all_ones_square(cpp::integral_constant<size_t, 258>{});
  check_all_ones_square(cpp::integral_constant<size_t, 259>{});
  check_all_ones_square(cpp::integral_constant<size_t, 261>{});
  check_all_ones_square(cpp::integral_constant<size_t, 520>{});

  // Asymmetric M != N with column carries > 255:
  //   (2^(8*M) - 1) * (2^(8*N) - 1) = 2^(8*(M+N)) - 2^(8*M) - 2^(8*N) + 1
  // For M > N:
  //   full[0] = 0x01, full[1..N-1] = 0x00, full[N..M-1] = 0xFF,
  //   full[M] = 0xFE, full[M+1..M+N-1] = 0xFF.
  {
    constexpr size_t M = 300;
    constexpr size_t N = 260;
    cpp::array<uint8_t, M> lhs{};
    cpp::array<uint8_t, N> rhs{};
    for (uint8_t &v : lhs)
      v = 0xFF;
    for (uint8_t &v : rhs)
      v = 0xFF;

    cpp::array<uint8_t, M + N> full{};
    EXPECT_EQ(multiword::multiply_with_carry(full, lhs, rhs), uint8_t(0));
    EXPECT_EQ(full[0], uint8_t(0x01));
    for (size_t i = 1; i < N; ++i)
      EXPECT_EQ(full[i], uint8_t(0x00));
    for (size_t i = N; i < M; ++i)
      EXPECT_EQ(full[i], uint8_t(0xFF));
    EXPECT_EQ(full[M], uint8_t(0xFE));
    for (size_t i = M + 1; i < M + N; ++i)
      EXPECT_EQ(full[i], uint8_t(0xFF));
  }

  // Non-uniform 2112-bit operands: compare uint8_t (264 words, wide carry)
  // against uint32_t (66 words, single-word carry) across multiply_with_carry,
  // multiply_lo, and quick_mul_hi.
  {
    constexpr size_t N_BYTES = 264;
    constexpr size_t N_U32 = N_BYTES / 4;
    using U32Big = BigInt<8 * N_BYTES, false, uint32_t>;

    cpp::array<uint8_t, N_BYTES> a8{};
    cpp::array<uint8_t, N_BYTES> b8{};
    for (size_t i = 0; i < N_BYTES; ++i) {
      a8[i] = static_cast<uint8_t>(0xFFU - (i % 7U));
      b8[i] = static_cast<uint8_t>(0xFEU - ((3U * i) % 5U));
    }

    auto to_u32 = [](const auto &src) {
      constexpr size_t BYTES = cpp::remove_cvref_t<decltype(src)>{}.size();
      BigInt<8 * BYTES, false, uint32_t> out{};
      for (size_t i = 0; i < BYTES / 4; ++i) {
        uint32_t w = 0;
        for (size_t b = 0; b < 4; ++b)
          w |= static_cast<uint32_t>(src[4 * i + b]) << (8 * b);
        out[i] = w;
      }
      return out;
    };

    U32Big a32 = to_u32(a8);
    U32Big b32 = to_u32(b8);

    cpp::array<uint8_t, 2 * N_BYTES> full8{};
    EXPECT_EQ(multiword::multiply_with_carry(full8, a8, b8), uint8_t(0));
    auto full32 = a32.ful_mul(b32);
    auto full8_as_32 = to_u32(full8);
    for (size_t i = 0; i < 2 * N_U32; ++i)
      EXPECT_EQ(full8_as_32[i], full32[i]);

    auto lo8 = multiword::multiply_lo(a8, b8);
    U32Big lo32 = a32 * b32;
    U32Big lo8_as_32 = to_u32(lo8);
    for (size_t i = 0; i < N_U32; ++i)
      EXPECT_EQ(lo8_as_32[i], lo32[i]);

    cpp::array<uint8_t, N_BYTES> qhi8{};
    multiword::quick_mul_hi(qhi8, a8, b8);
    U32Big exact_hi32{};
    for (size_t i = 0; i < N_U32; ++i)
      exact_hi32[i] = full32[N_U32 + i];
    U32Big qhi8_as_32 = to_u32(qhi8);
    EXPECT_TRUE(qhi8_as_32 <= exact_hi32);
    EXPECT_TRUE(exact_hi32 - qhi8_as_32 <= U32Big(N_BYTES - 1));
  }
}

TEST(LlvmLibcUIntClassTest, ScalarMultiplyWithCarry) {
  auto check_word = [](auto tag) {
    using Word = decltype(tag);
    constexpr Word MAX = cpp::numeric_limits<Word>::max();

    // Single-word (B - 1) * (B - 1) = (B - 2) * B + 1.
    cpp::array<Word, 1> single{MAX};
    EXPECT_EQ(multiword::scalar_multiply_with_carry(single, MAX),
              static_cast<Word>(MAX - 1));
    EXPECT_EQ(single[0], Word(1));

    // Single-word zero and identity cases return carry 0.
    cpp::array<Word, 1> z{MAX};
    EXPECT_EQ(multiword::scalar_multiply_with_carry(z, Word(0)), Word(0));
    EXPECT_EQ(z[0], Word(0));

    cpp::array<Word, 1> id{MAX};
    EXPECT_EQ(multiword::scalar_multiply_with_carry(id, Word(1)), Word(0));
    EXPECT_EQ(id[0], MAX);

    // Multi-word (B^4 - 1) * (B - 1) = (B - 2) * B^4 + (B^4 - B) + 1:
    //   dst = {1, B - 1, B - 1, B - 1}, carry = B - 2.
    cpp::array<Word, 4> quad{MAX, MAX, MAX, MAX};
    EXPECT_EQ(multiword::scalar_multiply_with_carry(quad, MAX),
              static_cast<Word>(MAX - 1));
    EXPECT_EQ(quad[0], Word(1));
    EXPECT_EQ(quad[1], MAX);
    EXPECT_EQ(quad[2], MAX);
    EXPECT_EQ(quad[3], MAX);
  };

  check_word(uint8_t{});
  check_word(uint16_t{});
  check_word(uint32_t{});
#ifdef LIBC_TYPES_HAS_INT64
  check_word(uint64_t{});
#endif // LIBC_TYPES_HAS_INT64

  // Verify BigInt::mul(WordType) return value and in-place result against
  // ful_mul across word widths.
  auto check_bigint_mul = [](auto a, auto x) {
    using IntType = decltype(a);
    using Word = typename IntType::word_type;
    auto full = a.ful_mul(BigInt<IntType::WORD_SIZE, false, Word>(x));
    Word carry = a.mul(x);
    for (size_t i = 0; i < IntType::WORD_COUNT; ++i)
      EXPECT_EQ(a[i], full[i]);
    EXPECT_EQ(carry, full[IntType::WORD_COUNT]);
  };

  check_bigint_mul(
      BigInt<64, false, uint16_t>({0xFFFFU, 0x1234U, 0xABCDU, 0xFFFFU}),
      uint16_t(0xFFFFU));
  check_bigint_mul(BigInt<128, false, uint32_t>({0xFFFF'FFFFU, 0x8000'0001U,
                                                 0x1234'5678U, 0xFEDC'BA98U}),
                   uint32_t(0xFFFF'FFFFU));
#ifdef LIBC_TYPES_HAS_INT64
  check_bigint_mul(
      LL_UInt256({0xFFFF'FFFF'FFFF'FFFFULL, 0x8000'0000'0000'0001ULL,
                  0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL}),
      uint64_t(0xFFFF'FFFF'FFFF'FFFFULL));
#endif // LIBC_TYPES_HAS_INT64

  // Constexpr check on single-word carry.
  constexpr auto CE_CARRY = []() {
    cpp::array<uint8_t, 1> v{0xFF};
    uint8_t c = multiword::scalar_multiply_with_carry(v, uint8_t(0xFF));
    return static_cast<uint16_t>(v[0]) | (static_cast<uint16_t>(c) << 8);
  }();
  static_assert(CE_CARRY == 0xFE01U);
}

TEST(LlvmLibcUIntClassTest, SignedFulMul) {
  using S16 = BigInt<16, true, uint16_t>;
  using S32_16 = BigInt<32, true, uint16_t>;
  using S48_16 = BigInt<48, true, uint16_t>;

  // Constexpr checks for multiword::mul2_signed<uint8_t>.
  constexpr auto check_smul8 = [](uint8_t a, uint8_t b, uint8_t lo,
                                  uint8_t hi) {
    auto p = multiword::mul2_signed<uint8_t>(a, b);
    return p[0] == lo && p[1] == hi;
  };
  static_assert(check_smul8(0xFFU, 0x01U, 0xFFU, 0xFFU));
  static_assert(check_smul8(0xFFU, 0xFFU, 0x01U, 0x00U));
  static_assert(check_smul8(0x80U, 0x80U, 0x00U, 0x40U));
  static_assert(check_smul8(0x80U, 0x7FU, 0x80U, 0xC0U));

  // Constexpr checks for symmetric and asymmetric signed ful_mul.
  static_assert(S16(-1).ful_mul(S16(1)) == S32_16(-1));
  static_assert(S16(1).ful_mul(S16(-1)) == S32_16(-1));
  static_assert(S16(-1).ful_mul(S16(-1)) == S32_16(1));
  static_assert(S16::min().ful_mul(S16::min()) == S32_16({0x0000U, 0x4000U}));
  static_assert(S16::min().ful_mul(S16::max()) == S32_16({0x8000U, 0xC000U}));
  static_assert(S16(-1).ful_mul(S32_16(-3)) == S48_16(3));
  static_assert(S16(3).ful_mul(S32_16(-1)) == S48_16(-3));
  static_assert(S32_16(-3).ful_mul(S16(5)) == S48_16(-15));

  // Verify a.ful_mul(b) matches explicit sign-extension + operator* and
  // commutes with b.ful_mul(a).
  auto check_signed_ful_mul = [](auto a, auto b) {
    using A = decltype(a);
    using B = decltype(b);
    using Wide = BigInt<A::BITS + B::BITS, true, typename A::word_type>;
    Wide got = a.ful_mul(b);
    Wide rev = b.ful_mul(a);
    Wide expected = Wide(a) * Wide(b);
    for (size_t i = 0; i < Wide::WORD_COUNT; ++i) {
      EXPECT_EQ(got[i], expected[i]);
      EXPECT_EQ(rev[i], expected[i]);
    }
  };

  // Single-word 16-bit signed: cross-check against int32_t and Wide.
  constexpr int16_t I16_VALS[] = {0,     1,      -1,    2,     -2,
                                  12345, -12345, 32767, -32768};
  for (int16_t av : I16_VALS) {
    for (int16_t bv : I16_VALS) {
      S16 a(av);
      S16 b(bv);
      check_signed_ful_mul(a, b);
      int32_t prod32 = static_cast<int32_t>(av) * static_cast<int32_t>(bv);
      EXPECT_EQ(static_cast<int32_t>(a.ful_mul(b)), prod32);
    }
  }

  // Asymmetric 16 x 32 (uint16_t words) and symmetric 64 x 64 (uint16_t words).
  constexpr S32_16 S32_16_VALS[] = {S32_16(0),
                                    S32_16(1),
                                    S32_16(-1),
                                    S32_16::min(),
                                    S32_16::max(),
                                    S32_16({0x8001U, 0xFFFFU}),
                                    S32_16({0xFFFFU, 0x7FFFU})};
  for (int16_t av : I16_VALS) {
    for (const auto &b : S32_16_VALS)
      check_signed_ful_mul(S16(av), b);
  }

  using S64_16 = BigInt<64, true, uint16_t>;
  constexpr S64_16 S64_16_VALS[] = {
      S64_16(0),
      S64_16(1),
      S64_16(-1),
      S64_16::min(),
      S64_16::max(),
      S64_16({0xFFFFU, 0x0000U, 0xFFFFU, 0x8000U}),
      S64_16({0x1234U, 0x5678U, 0x9ABCU, 0xDEF0U}),
  };
  for (const auto &a : S64_16_VALS)
    for (const auto &b : S64_16_VALS)
      check_signed_ful_mul(a, b);

  // 32-bit word types: symmetric 32 x 32 and asymmetric 128 x 64.
  using S32 = BigInt<32, true, uint32_t>;
  using S64_32 = BigInt<64, true, uint32_t>;
  using S128_32 = BigInt<128, true, uint32_t>;
  static_assert(S32(-1).ful_mul(S32(1)) == S64_32(-1));
  static_assert(S32(-1).ful_mul(S32(-1)) == S64_32(1));
  static_assert(S32::min().ful_mul(S32::min()) ==
                S64_32({0x0000'0000U, 0x4000'0000U}));
  constexpr int32_t I32_VALS[] = {
      0,
      1,
      -1,
      2,
      -2,
      0x1234'5678,
      -0x1234'5678,
      cpp::numeric_limits<int32_t>::max(),
      cpp::numeric_limits<int32_t>::min(),
  };
  for (int32_t av : I32_VALS) {
    for (int32_t bv : I32_VALS) {
      check_signed_ful_mul(S32(av), S32(bv));
#ifdef LIBC_TYPES_HAS_INT64
      int64_t prod64 = static_cast<int64_t>(av) * static_cast<int64_t>(bv);
      EXPECT_EQ(static_cast<int64_t>(S32(av).ful_mul(S32(bv))), prod64);
#endif // LIBC_TYPES_HAS_INT64
    }
  }

  constexpr S128_32 S128_32_VALS[] = {
      S128_32(0),
      S128_32(1),
      S128_32(-1),
      S128_32::min(),
      S128_32::max(),
      S128_32({0xFFFF'FFFFU, 0x0000'0000U, 0xFFFF'FFFFU, 0x8000'0000U}),
      S128_32({0x1234'5678U, 0x9ABC'DEF0U, 0xFEDC'BA98U, 0x8765'4321U}),
  };
  constexpr S64_32 S64_32_VALS[] = {
      S64_32(0),
      S64_32(1),
      S64_32(-1),
      S64_32::min(),
      S64_32::max(),
      S64_32({0xFFFF'FFFFU, 0x8000'0000U}),
      S64_32({0x89AB'CDEFU, 0x7654'3210U}),
  };
  for (const auto &a : S128_32_VALS)
    for (const auto &b : S64_32_VALS)
      check_signed_ful_mul(a, b);

#ifdef LIBC_TYPES_HAS_INT64
  // 64-bit word types: symmetric 64 x 64, symmetric 128 x 128, and
  // asymmetric 128 x 64.
  using S64 = BigInt<64, true, uint64_t>;
  using S128_64 = BigInt<128, true, uint64_t>;
  static_assert(S64(-1).ful_mul(S64(1)) == S128_64(-1));
  static_assert(S64(-1).ful_mul(S64(-1)) == S128_64(1));
  static_assert(S64::min().ful_mul(S64::min()) ==
                S128_64({0x0000'0000'0000'0000ULL, 0x4000'0000'0000'0000ULL}));
  constexpr S64 S64_VALS[] = {
      S64(0),
      S64(1),
      S64(-1),
      S64::min(),
      S64::max(),
      S64({0xFFFF'FFFF'FFFF'FFFFULL}),
      S64({0x8000'0000'0000'0001ULL}),
      S64({0x1234'5678'9ABC'DEF0ULL}),
  };
  constexpr S128_64 S128_64_VALS[] = {
      S128_64(0),
      S128_64(1),
      S128_64(-1),
      S128_64::min(),
      S128_64::max(),
      S128_64({0xFFFF'FFFF'FFFF'FFFFULL, 0x8000'0000'0000'0000ULL}),
      S128_64({0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL}),
  };
  for (const auto &a : S64_VALS)
    for (const auto &b : S64_VALS)
      check_signed_ful_mul(a, b);
  for (const auto &a : S128_64_VALS) {
    for (const auto &b : S128_64_VALS)
      check_signed_ful_mul(a, b);
    for (const auto &b : S64_VALS)
      check_signed_ful_mul(a, b);
  }
#endif // LIBC_TYPES_HAS_INT64

#ifdef LIBC_TYPES_HAS_INT128
  // __uint128_t word types (exercises mul2 half-word fallback + 128-bit
  // sub_with_borrow): symmetric 128 x 128 and asymmetric 256 x 128.
  using S128_128 = BigInt<128, true, __uint128_t>;
  using S256_128 = BigInt<256, true, __uint128_t>;
  constexpr __uint128_t HI_BIT = __uint128_t(1) << 127;
  static_assert(S128_128(-1).ful_mul(S128_128(1)) == S256_128(-1));
  static_assert(S128_128(-1).ful_mul(S128_128(-1)) == S256_128(1));
  static_assert(S128_128::min().ful_mul(S128_128::min()) ==
                S256_128({0, __uint128_t(1) << 126}));
  constexpr S128_128 S128_128_VALS[] = {
      S128_128(0),     S128_128(1),
      S128_128(-1),    S128_128::min(),
      S128_128::max(), S128_128({HI_BIT | 0x1234'5678'9ABC'DEF0ULL}),
  };
  constexpr S256_128 S256_128_VALS[] = {
      S256_128(0),
      S256_128(1),
      S256_128(-1),
      S256_128::min(),
      S256_128::max(),
      S256_128({~__uint128_t(0), HI_BIT | 0xFEDC'BA98'7654'3210ULL}),
  };
  for (const auto &a : S128_128_VALS)
    for (const auto &b : S128_128_VALS)
      check_signed_ful_mul(a, b);
  for (const auto &a : S256_128_VALS)
    for (const auto &b : S128_128_VALS)
      check_signed_ful_mul(a, b);
#endif // LIBC_TYPES_HAS_INT128
}

TEST(LlvmLibcUIntClassTest, RShiftSticky) {
  auto check_rshift_sticky = [](const auto &orig) {
    using IntT = cpp::remove_cvref_t<decltype(orig)>;
    constexpr size_t BITS = IntT::BITS;
    for (size_t s = 0; s <= BITS + 2; ++s) {
      IntT x = orig;
      bool sticky = x.rshift_sticky(s);
      IntT expected = (s < BITS) ? (orig >> s) : IntT(0);
      bool expected_sticky =
          (s > 0) && !orig.is_zero() &&
          (s >= BITS || static_cast<size_t>(cpp::countr_zero(orig)) < s);
      EXPECT_TRUE(x == expected);
      EXPECT_EQ(sticky, expected_sticky);
    }
  };

  // Constexpr checks for N = 1, 2, 3, 4.
  constexpr auto rshift_const = [](auto x, size_t s) {
    struct Res {
      decltype(x) val;
      bool sticky;
    };
    bool st = x.rshift_sticky(s);
    return Res{x, st};
  };
  constexpr auto c1 = rshift_const(BigInt<16, false, uint16_t>(0xA505U), 2);
  static_assert(c1.val == BigInt<16, false, uint16_t>(0x2941U) && c1.sticky);
  constexpr auto c2 = rshift_const(BigInt<16, false, uint16_t>(0xA504U), 2);
  static_assert(c2.val == BigInt<16, false, uint16_t>(0x2941U) && !c2.sticky);
  constexpr auto c3 = rshift_const(
      BigInt<48, false, uint16_t>({0x0000U, 0x0001U, 0x8000U}), 16);
  static_assert(c3.val ==
                    BigInt<48, false, uint16_t>({0x0001U, 0x8000U, 0x0000U}) &&
                !c3.sticky);
  constexpr auto c4 =
      rshift_const(UInt<256>({0ULL, 1ULL, 0ULL, 0x8000'0000'0000'0000ULL}), 65);
  static_assert(c4.val ==
                    UInt<256>({0ULL, 0ULL, 0x4000'0000'0000'0000ULL, 0ULL}) &&
                c4.sticky);

  // N = 1, 2, 3, 4, 8 with uint16_t words.
  check_rshift_sticky(BigInt<16, false, uint16_t>(0U));
  check_rshift_sticky(BigInt<16, false, uint16_t>(0x8001U));
  check_rshift_sticky(BigInt<32, false, uint16_t>({0x0000U, 0x8000U}));
  check_rshift_sticky(BigInt<32, false, uint16_t>({0x0001U, 0xA55AU}));
  check_rshift_sticky(BigInt<48, false, uint16_t>({0x0000U, 0x4000U, 0x8001U}));
  check_rshift_sticky(
      BigInt<64, false, uint16_t>({0x0000U, 0x0000U, 0x0001U, 0x8000U}));
  check_rshift_sticky(
      BigInt<64, false, uint16_t>({0x0001U, 0x2345U, 0x6789U, 0xABCDU}));
  check_rshift_sticky(
      BigInt<128, false, uint16_t>({0x0000U, 0x0000U, 0x0000U, 0x0000U, 0x1000U,
                                    0x2000U, 0x3000U, 0x8000U}));

  // Direct multiword::rshift_sticky check on narrow uint8_t words.
  {
    cpp::array<uint8_t, 3> a = {0x00U, 0x01U, 0x80U};
    EXPECT_FALSE(multiword::rshift_sticky(a, 8));
    EXPECT_EQ(a[0], uint8_t(0x01U));
    EXPECT_EQ(a[1], uint8_t(0x80U));
    EXPECT_EQ(a[2], uint8_t(0x00U));
    EXPECT_TRUE(multiword::rshift_sticky(a, 1));
    EXPECT_EQ(a[0], uint8_t(0x00U));
    EXPECT_EQ(a[1], uint8_t(0x40U));
    EXPECT_EQ(a[2], uint8_t(0x00U));
  }

  // 128-bit, 256-bit (N = 4 barrel shift), and 512-bit (N = 8 loop).
  check_rshift_sticky(LL_UInt128(0));
  check_rshift_sticky(LL_UInt128({0ULL, 0x8000'0000'0000'0001ULL}));
  check_rshift_sticky(
      LL_UInt128({0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL}));
  check_rshift_sticky(LL_UInt256(0));
  check_rshift_sticky(LL_UInt256({0ULL, 0ULL, 0ULL, 1ULL}));
  check_rshift_sticky(LL_UInt256({1ULL, 0ULL, 0ULL, 0x8000'0000'0000'0000ULL}));
  check_rshift_sticky(
      LL_UInt256({0x0000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL,
                  0x1234'5678'9ABC'DEF0ULL, 0xFEDC'BA98'7654'3211ULL}));
  check_rshift_sticky(
      LL_UInt512({0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 1ULL, 0xAAAA'BBBB'CCCC'DDDDULL,
                  0x8000'0000'0000'0001ULL}));
}

TEST(LlvmLibcUIntClassTest, ExtractBits) {
  auto check_extract = [](auto tag, const auto &x) {
    using OutT = typename decltype(tag)::type;
    using IntT = cpp::remove_cvref_t<decltype(x)>;
    constexpr size_t BITS = IntT::BITS;
    for (size_t pos = 0; pos <= BITS + 2; ++pos) {
      OutT actual = x.template extract_bits<OutT>(pos);
      OutT expected = (pos < BITS) ? static_cast<OutT>(x >> pos) : OutT(0);
      EXPECT_TRUE(actual == expected);
    }
  };

  // Constexpr checks: narrow, word-sized, and multi-word outputs.
  constexpr UInt<256> v256({0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL,
                            0x1122'3344'5566'7788ULL,
                            0x99AA'BBCC'DDEE'FF00ULL});
  static_assert(v256.extract_bits<uint32_t>(0) == 0x89AB'CDEFU);
  static_assert(v256.extract_bits<uint64_t>(0) == 0x0123'4567'89AB'CDEFULL);
  static_assert(v256.extract_bits<uint64_t>(64) == 0xFEDC'BA98'7654'3210ULL);
  static_assert(v256.extract_bits<uint64_t>(60) == 0xEDCB'A987'6543'2100ULL);
  static_assert(v256.extract_bits<uint64_t>(256) == 0ULL);
  static_assert(
      v256.extract_bits<UInt<128>>(64) ==
      UInt<128>({0xFEDC'BA98'7654'3210ULL, 0x1122'3344'5566'7788ULL}));
#ifdef LIBC_TYPES_HAS_INT128
  static_assert(v256.extract_bits<__uint128_t>(64) ==
                ((static_cast<__uint128_t>(0x1122'3344'5566'7788ULL) << 64) |
                 0xFEDC'BA98'7654'3210ULL));
#endif // LIBC_TYPES_HAS_INT128

  // Exhaustive bit positions for multiple word counts and output widths.
  check_extract(cpp::type_identity<uint8_t>{},
                BigInt<48, false, uint16_t>({0x1234U, 0x5678U, 0x9ABCU}));
  check_extract(cpp::type_identity<uint16_t>{},
                BigInt<48, false, uint16_t>({0x1234U, 0x5678U, 0x9ABCU}));
  check_extract(cpp::type_identity<uint32_t>{},
                BigInt<48, false, uint16_t>({0x1234U, 0x5678U, 0x9ABCU}));
  check_extract(cpp::type_identity<uint32_t>{},
                BigInt<128, false, uint32_t>(
                    {0x1122'3344U, 0x5566'7788U, 0x99AA'BBCCU, 0xDDEE'FF01U}));
  check_extract(cpp::type_identity<uint64_t>{},
                BigInt<128, false, uint32_t>(
                    {0x1122'3344U, 0x5566'7788U, 0x99AA'BBCCU, 0xDDEE'FF01U}));
  check_extract(cpp::type_identity<uint32_t>{}, v256);
  check_extract(cpp::type_identity<uint64_t>{}, v256);
  check_extract(cpp::type_identity<UInt<128>>{}, v256);
#ifdef LIBC_TYPES_HAS_INT128
  check_extract(cpp::type_identity<__uint128_t>{}, v256);
#endif // LIBC_TYPES_HAS_INT128
}

} // namespace LIBC_NAMESPACE_DECL
