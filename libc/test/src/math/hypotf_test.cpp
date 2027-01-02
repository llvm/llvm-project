//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// MPFR tests for hypotf.
///
//===----------------------------------------------------------------------===//

#include "HypotTest.h"
#include "hypotf_hard_to_round.h"

#include "src/__support/FPUtil/hypot.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/math/hypotf_double_eval.h"
#include "src/__support/math/hypotf_float_eval.h"
#include "src/__support/math/hypotf_integer_eval.h"
#include "src/math/hypotf.h"

#define LIST_HYPOTF_TESTS(suffix, func)                                        \
  using LlvmLibcHypotfTest##suffix = HypotTestTemplate<float>;                 \
  TEST_F(LlvmLibcHypotfTest##suffix, SpecialNumbers) {                         \
    test_special_numbers(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcHypotfTest##suffix, SubnormalRange) {                         \
    test_subnormal_range(&func);                                               \
  }                                                                            \
  TEST_F(LlvmLibcHypotfTest##suffix, NormalRange) {                            \
    test_normal_range(&func);                                                  \
  }                                                                            \
  TEST_F(LlvmLibcHypotfTest##suffix, TrickyInputs) {                           \
    test_input_list(&func, N_HARD_TO_ROUND, HYPOTF_HARD_TO_ROUND);             \
  }

LIBC_NOINLINE float hypotf_fputil(float x, float y) {
  return LIBC_NAMESPACE::fputil::hypot<float>(x, y);
}

LIST_HYPOTF_TESTS(Default, LIBC_NAMESPACE::hypotf)
LIST_HYPOTF_TESTS(DoubleEval, LIBC_NAMESPACE::math::double_eval::hypotf)
LIST_HYPOTF_TESTS(FloatEval, LIBC_NAMESPACE::math::float_eval::hypotf)
LIST_HYPOTF_TESTS(IntegerEval, LIBC_NAMESPACE::math::integer_eval::hypotf)
LIST_HYPOTF_TESTS(FPUtil, hypotf_fputil)
