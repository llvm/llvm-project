//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// MPFR unit tests for hypotf128.
///
//===----------------------------------------------------------------------===//

#include "HypotTest.h"

#include "src/__support/CPP/bit.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/float128.h"
#include "src/__support/integer_literals.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/math/hypotf128_double_eval.h"
#include "src/__support/math/hypotf128_float_eval.h"
#include "src/__support/math/hypotf128_integer_eval.h"
#include "src/math/hypotf128.h"

using LIBC_NAMESPACE::operator""_u128;

#ifndef LIBC_TYPES_HAS_NATIVE_FLOAT128
using float128 = LIBC_NAMESPACE::fputil::Float128;
#endif // LIBC_TYPES_HAS_NATIVE_FLOAT128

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

class Hypotf128MpfrTest : public HypotTestTemplate<float128> {
public:
  using Func = float128 (*)(float128, float128);

  void test_edge_cases(Func func) {
    using FPBits = LIBC_NAMESPACE::fputil::FPBits<float128>;
    const mpfr::BinaryInput<float128> INPUTS[] = {
        // Exact midpoints (even and odd lower neighbors).
        {FPBits(0x406f0000'00000000'01000000'00000000_u128).get_val(),
         FPBits(0x40370000'00000000'00800000'00000000_u128).get_val()},
        {FPBits(0x406fb000'00000000'02400000'00000000_u128).get_val(),
         FPBits(0x40382000'00000000'00c00000'00000000_u128).get_val()},
        // Hard-to-round Ziv boundary inputs for all four rounding modes.
        {FPBits(0x3ffff981'78a5e5c1'cbe7dc00'5eb0b9dd_u128).get_val(),
         FPBits(0x3ffcfd81'788575c1'caffd3ac'9559ed5e_u128).get_val()},
        {FPBits(0x3ffff981'78a5e5c1'cbe7dc00'5eb0b9dd_u128).get_val(),
         FPBits(0x3ffcfd81'788575c1'caffd3ac'9559ed7e_u128).get_val()},
        // Large exponent difference boundary (dn = 56, 57) near max_normal.
        {FPBits::max_normal().get_val(),
         FPBits(0x7fc60000'00000000'00000000'00000000_u128).get_val()},
        {FPBits::max_normal().get_val(),
         FPBits(0x7fc50000'00000000'00000000'00000000_u128).get_val()},
        // Normal + subnormal pair (dn < 57 and dn >= 57).
        {FPBits::min_normal().get_val(), FPBits::max_subnormal().get_val()},
        {FPBits::min_normal().get_val(), FPBits::min_subnormal().get_val()},
        {FPBits(0x00390000'00000000'00000000'00000000_u128).get_val(),
         FPBits::max_subnormal().get_val()},
        // Binade carry boundary near 2^128.
        {FPBits(0x3fff6a09'e667f3bc'c908b2fb'1366ea95_u128).get_val(),
         FPBits(0x3fff6a09'e667f3bc'c908b2fb'1366ea95_u128).get_val()},
        {FPBits(0x7ffe6a09'e667f3bc'c908b2fb'1366ea95_u128).get_val(),
         FPBits(0x7ffe6a09'e667f3bc'c908b2fb'1366ea95_u128).get_val()},
        {FPBits(0x7ffe6a09'e667f3bc'c908b2fb'1366ea94_u128).get_val(),
         FPBits(0x7ffe6a09'e667f3bc'c908b2fb'1366ea95_u128).get_val()},
        // Exact subnormal Pythagorean triple.
        {FPBits(0x00006000'00000000'00000000'00000000_u128).get_val(),
         FPBits(0x00008000'00000000'00000000'00000000_u128).get_val()},
    };
    test_input_list(func, sizeof(INPUTS) / sizeof(INPUTS[0]), INPUTS);
  }
};

#define LIST_HYPOTF128_TESTS(suffix, func)                                     \
  using LlvmLibcHypotf128Test##suffix = Hypotf128MpfrTest;                     \
  TEST_F(LlvmLibcHypotf128Test##suffix, SpecialNumbers) {                      \
    test_special_numbers(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcHypotf128Test##suffix, SubnormalRange) {                      \
    test_subnormal_range(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcHypotf128Test##suffix, NormalRange) {                         \
    test_normal_range(&func);                                                  \
  }                                                                            \
  TEST_F(LlvmLibcHypotf128Test##suffix, EdgeCases) { test_edge_cases(&func); }

LIST_HYPOTF128_TESTS(Default, LIBC_NAMESPACE::hypotf128)
LIST_HYPOTF128_TESTS(DoubleEval, hypotf128_double_eval)
LIST_HYPOTF128_TESTS(FloatEval, hypotf128_float_eval)
LIST_HYPOTF128_TESTS(IntegerEval, hypotf128_integer_eval)
