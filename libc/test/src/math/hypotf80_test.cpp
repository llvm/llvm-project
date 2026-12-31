//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// MPFR unit tests for hypotf80.
///
//===----------------------------------------------------------------------===//

#include "HypotTest.h"

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/float80.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/math/hypotf80_double_eval.h"
#include "src/__support/math/hypotf80_float_eval.h"
#include "src/__support/math/hypotf80_integer_eval.h"
#include "src/math/hypotf80.h"

static float80 make_f80(uint16_t exp, uint64_t sig) {
  using FPBits = LIBC_NAMESPACE::fputil::FPBits<float80>;
  using StorageType = typename FPBits::StorageType;
  return FPBits((static_cast<StorageType>(exp) << 64) |
                static_cast<StorageType>(sig))
      .get_val();
}

class Hypotf80MpfrTest : public HypotTestTemplate<float80> {
public:
  using Func = float80 (*)(float80, float80);

  void test_edge_cases(Func func) {
    using FPBits = LIBC_NAMESPACE::fputil::FPBits<float80>;
    const mpfr::BinaryInput<float80> INPUTS[] = {
        // Exact midpoints (even and odd lower neighbors).
        {make_f80(0x403eU, 0x9000'0000'c000'0000ULL),
         make_f80(0x401eU, 0xc000'0000'8000'0000ULL)},
        {make_f80(0x403eU, 0xc000'0001'8000'0000ULL),
         make_f80(0x401fU, 0xc000'0000'c000'0000ULL)},
        // Large exponent difference boundary (d = 32, 33) near max_normal.
        {FPBits::max_normal().get_val(),
         make_f80(0x7fdeU, 0x8000'0000'0000'0000ULL)},
        {FPBits::max_normal().get_val(),
         make_f80(0x7fddU, 0x8000'0000'0000'0000ULL)},
        // Normal + subnormal pair (d <= 32 and d >= 33).
        {FPBits::min_normal().get_val(), FPBits::max_subnormal().get_val()},
        {FPBits::min_normal().get_val(), FPBits::min_subnormal().get_val()},
        {make_f80(0x0021U, 0x8000'0000'0000'0000ULL),
         FPBits::max_subnormal().get_val()},
        // Binade carry boundary near 2^64 and overflow boundary.
        {make_f80(0x3fffU, 0xb504'f333'f9de'6484ULL),
         make_f80(0x3fffU, 0xb504'f333'f9de'6484ULL)},
        {make_f80(0x7ffeU, 0xb504'f333'f9de'6484ULL),
         make_f80(0x7ffeU, 0xb504'f333'f9de'6484ULL)},
        {make_f80(0x7ffeU, 0xb504'f333'f9de'6485ULL),
         make_f80(0x7ffeU, 0xb504'f333'f9de'6484ULL)},
        // Aligned sum S = 2^130 - 4 (sqrt(s_d) rounds to 2.0 in FE_UPWARD).
        {make_f80(0x3fffU, 0xffff'ffff'ffff'ffffULL),
         make_f80(0x3fe0U, 0xb504'f333'f9de'6484ULL)},
        {make_f80(0x7ffeU, 0xffff'ffff'ffff'ffffULL),
         make_f80(0x7fdfU, 0xb504'f333'f9de'6484ULL)},
        // Exact subnormal Pythagorean triple.
        {make_f80(0x0000U, 0x3000'0000'0000'0000ULL),
         make_f80(0x0000U, 0x4000'0000'0000'0000ULL)},
    };
    test_input_list(func, sizeof(INPUTS) / sizeof(INPUTS[0]), INPUTS);
  }
};

#define LIST_HYPOTF80_TESTS(suffix, func)                                      \
  using LlvmLibcHypotf80Test##suffix = Hypotf80MpfrTest;                       \
  TEST_F(LlvmLibcHypotf80Test##suffix, SpecialNumbers) {                       \
    test_special_numbers(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcHypotf80Test##suffix, SubnormalRange) {                       \
    test_subnormal_range(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcHypotf80Test##suffix, NormalRange) {                          \
    test_normal_range(&func);                                                  \
  }                                                                            \
  TEST_F(LlvmLibcHypotf80Test##suffix, EdgeCases) { test_edge_cases(&func); }

LIST_HYPOTF80_TESTS(Default, LIBC_NAMESPACE::hypotf80)
LIST_HYPOTF80_TESTS(DoubleEval, LIBC_NAMESPACE::math::double_eval::hypotf80)
LIST_HYPOTF80_TESTS(FloatEval, LIBC_NAMESPACE::math::float_eval::hypotf80)
LIST_HYPOTF80_TESTS(IntegerEval, LIBC_NAMESPACE::math::integer_eval::hypotf80)
