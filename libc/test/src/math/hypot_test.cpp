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

#include "src/__support/math/hypot_double_eval.h"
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
  TEST_F(LlvmLibcHypotTest##suffix, NormalRange) { test_normal_range(&func); }

LIST_HYPOT_TESTS(Default, LIBC_NAMESPACE::hypot)
LIST_HYPOT_TESTS(DoubleEval, LIBC_NAMESPACE::math::double_eval::hypot)
LIST_HYPOT_TESTS(IntegerEval, LIBC_NAMESPACE::math::integer_eval::hypot)
