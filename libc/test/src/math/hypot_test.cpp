//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// MPFR tests for hypot.
///
//===----------------------------------------------------------------------===//

#include "HypotTest.h"

#include "src/__support/FPUtil/hypot.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/math/hypot_double_eval.h"
#include "src/__support/math/hypot_float_eval.h"
#include "src/__support/math/hypot_integer_eval.h"
#include "src/math/hypot.h"

#define LIST_HYPOT_TESTS(suffix, func)                                         \
  using LlvmLibcHypotTest##suffix = HypotTestTemplate<double>;                 \
  TEST_F(LlvmLibcHypotTest##suffix, SpecialNumbers) {                          \
    test_special_numbers(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcHypotTest##suffix, SubnormalRange) {                          \
    test_subnormal_range(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcHypotTest##suffix, NormalRange) { test_normal_range(&func); } \
  TEST_F(LlvmLibcHypotTest##suffix, EdgeCases) {                               \
    constexpr mpfr::BinaryInput<double> INPUTS[] = {                           \
        {0x1.6a09e667f3b9cp+0, 0x1.6a09e667f3bcfp+0},                          \
        {0x1.6a09e667f3bcfp+0, 0x1.6a09e667f3b9cp+0},                          \
        {0x1.6a09e667f3bc3p+0, 0x1.6a09e667f3bd6p+0},                          \
        {0x1.0p+450, 0.0},                                                     \
        {0x1.0p+450, 0x1.0p-450},                                              \
        {0x1.6a132af1af105p+1023, 0x1.6a00a1a17af7ep+1023},                    \
        {0x1.6d80ab722e34ap+0, 0x1.6d80ab722e34ap-26},                         \
        {0x1.7b238bb6930c4p+0, 0x1.7b238bb6930c4p-26},                         \
        {0x0.aaf2565475e40p-1022, 0x0.3b8ad4382cc59p-1022},                    \
        {0x0.3b8ad4382cc59p-1022, 0x0.aaf2565475e40p-1022},                    \
    };                                                                         \
    test_input_list(                                                           \
        &func, static_cast<int>(sizeof(INPUTS) / sizeof(INPUTS[0])), INPUTS);  \
  }

LIBC_NOINLINE double hypot_fputil(double x, double y) {
  return LIBC_NAMESPACE::fputil::hypot<double>(x, y);
}

LIST_HYPOT_TESTS(Default, LIBC_NAMESPACE::hypot)
LIST_HYPOT_TESTS(DoubleEval, LIBC_NAMESPACE::math::double_eval::hypot)
LIST_HYPOT_TESTS(FloatEval, LIBC_NAMESPACE::math::float_eval::hypot)
LIST_HYPOT_TESTS(IntegerEval, LIBC_NAMESPACE::math::integer_eval::hypot)
LIST_HYPOT_TESTS(FPUtil, hypot_fputil)
