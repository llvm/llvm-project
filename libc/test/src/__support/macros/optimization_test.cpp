//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for optimization macros.
///
//===----------------------------------------------------------------------===//

#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/compiler.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/RoundingModeUtils.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
using LIBC_NAMESPACE::fputil::testing::RoundingMode;

namespace {

#if LIBC_HAS_CONSTANT_EVALUATION
constexpr float constexpr_do_not_optimize_check(float x) {
  LIBC_DO_NOT_OPTIMIZE(x);
  return x + 1.0f;
}
constexpr double constexpr_do_not_optimize_rounding_check(double x) {
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(x);
  return x + 1.0;
}
constexpr double constexpr_do_not_optimize_multi_check(float x, double y) {
  LIBC_DO_NOT_OPTIMIZE(x, y);
  return static_cast<double>(x) + y;
}
constexpr double constexpr_do_not_optimize_rounding_multi_check(float x,
                                                                double y) {
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(x, y);
  return static_cast<double>(x) + y;
}
constexpr float constexpr_force_eval_float_check(float x) {
  LIBC_FORCE_EVAL(x + 1.0f);
  return x + 1.0f;
}
constexpr double constexpr_force_eval_double_check(double x) {
  LIBC_FORCE_EVAL(x + 1.0);
  return x + 1.0;
}
constexpr double constexpr_force_eval_multi_check(float x, double y) {
  LIBC_FORCE_EVAL(x, y);
  return static_cast<double>(x) + y;
}
static_assert(constexpr_do_not_optimize_check(2.5f) == 3.5f);
static_assert(constexpr_do_not_optimize_rounding_check(2.5) == 3.5);
static_assert(constexpr_do_not_optimize_multi_check(1.5f, 2.5) == 4.0);
static_assert(constexpr_do_not_optimize_rounding_multi_check(1.5f, 2.5) == 4.0);
static_assert(constexpr_force_eval_float_check(2.5f) == 3.5f);
static_assert(constexpr_force_eval_double_check(2.5) == 3.5);
static_assert(constexpr_force_eval_multi_check(1.5f, 2.5) == 4.0);
#endif // LIBC_HAS_CONSTANT_EVALUATION

struct TestConsts {
  double a;
  double b;
};

constexpr TestConsts TEST_CONSTS = {1.5, -2.25};

} // namespace

class LlvmLibcOptimizationTest : public LIBC_NAMESPACE::testing::FEnvSafeTest {
};

TEST_F(LlvmLibcOptimizationTest, DoNotOptimizeFloatAndDouble) {
  // Single float argument:
  float f1 = 1.5f;
  float f2 = -1.5f;
  LIBC_DO_NOT_OPTIMIZE(f1);
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(f2);
  EXPECT_FP_EQ(f1, 1.5f);
  EXPECT_FP_EQ(f2, -1.5f);

  // Single double argument:
  double d1 = 2.25;
  double d2 = -2.25;
  LIBC_DO_NOT_OPTIMIZE(d1);
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(d2);
  EXPECT_FP_EQ(d1, 2.25);
  EXPECT_FP_EQ(d2, -2.25);

  // Two float arguments:
  float fa1 = 3.5f;
  float fb1 = -3.5f;
  float fa2 = 4.5f;
  float fb2 = -4.5f;
  LIBC_DO_NOT_OPTIMIZE(fa1, fb1);
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(fa2, fb2);
  EXPECT_FP_EQ(fa1, 3.5f);
  EXPECT_FP_EQ(fb1, -3.5f);
  EXPECT_FP_EQ(fa2, 4.5f);
  EXPECT_FP_EQ(fb2, -4.5f);

  // Two double arguments:
  double da1 = 5.25;
  double db1 = -5.25;
  double da2 = 6.25;
  double db2 = -6.25;
  LIBC_DO_NOT_OPTIMIZE(da1, db1);
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(da2, db2);
  EXPECT_FP_EQ(da1, 5.25);
  EXPECT_FP_EQ(db1, -5.25);
  EXPECT_FP_EQ(da2, 6.25);
  EXPECT_FP_EQ(db2, -6.25);

  // Mixed float and double arguments:
  float mf1 = 7.5f;
  double md1 = -7.25;
  float mf2 = 8.5f;
  double md2 = -8.25;
  LIBC_DO_NOT_OPTIMIZE(mf1, md1);
  LIBC_DO_NOT_OPTIMIZE_ROUNDING(mf2, md2);
  EXPECT_FP_EQ(mf1, 7.5f);
  EXPECT_FP_EQ(md1, -7.25);
  EXPECT_FP_EQ(mf2, 8.5f);
  EXPECT_FP_EQ(md2, -8.25);
}

TEST_F(LlvmLibcOptimizationTest, ForceEvalFloatAndDouble) {
  // Single float argument:
  float f1 = 1.5f;
  LIBC_FORCE_EVAL(f1);
  LIBC_FORCE_EVAL(f1 + 1.0f);

  // Single double argument:
  double d1 = 2.25;
  LIBC_FORCE_EVAL(d1);
  LIBC_FORCE_EVAL(d1 + 1.0);

  // Two float arguments:
  LIBC_FORCE_EVAL(f1, -f1);

  // Two double arguments:
  LIBC_FORCE_EVAL(d1, -d1);

  // Mixed float and double arguments:
  LIBC_FORCE_EVAL(f1, d1);
}

#ifndef LIBC_MATH_HAS_NO_EXCEPT
TEST_F(LlvmLibcOptimizationTest, ForceEvalPreservesInexact) {
  if (!(math_errhandling & MATH_ERREXCEPT))
    return;

  const volatile float vf_val = 0x1.001p+0f;
  LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
  float vf = vf_val;
  LIBC_FORCE_EVAL(vf * vf);
  EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_INEXACT), FE_INEXACT);

  const volatile double vd_val = 0x1.0000001p+0;
  LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
  double vd = vd_val;
  LIBC_FORCE_EVAL(vd * vd);
  EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_INEXACT), FE_INEXACT);
}
#endif // !LIBC_MATH_HAS_NO_EXCEPT

TEST_F(LlvmLibcOptimizationTest, LoadConstantsFrom) {
  const TestConsts *p =
      LIBC_NAMESPACE::details::load_constants_from(&TEST_CONSTS);
  EXPECT_EQ(p, &TEST_CONSTS);
  EXPECT_FP_EQ(p->a, 1.5);
  EXPECT_FP_EQ(p->b, -2.25);
}

#if !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY) &&                       \
    !defined(LIBC_COMPILER_IS_MSVC)
TEST_F(LlvmLibcOptimizationTest, DoNotOptimizeBlocksConstantFolding) {
  {
    ForceRoundingMode r(RoundingMode::Upward);
    if (r.success) {
      float one_f = 1.0f;
      double one_d = 1.0;
      LIBC_DO_NOT_OPTIMIZE(one_f, one_d);
      EXPECT_FP_EQ(one_f + 0x1.0p-50f, 0x1.000002p0f);
      EXPECT_FP_EQ(one_d + 0x1.0p-100, 0x1.0000000000001p0);

      float two_f = 2.0f;
      double two_d = 2.0;
      LIBC_DO_NOT_OPTIMIZE_ROUNDING(two_f, two_d);
      EXPECT_FP_EQ(two_f + 0x1.0p-50f, 0x1.000002p1f);
      EXPECT_FP_EQ(two_d + 0x1.0p-100, 0x1.0000000000001p1);
    }
  }
  {
    ForceRoundingMode r(RoundingMode::Downward);
    if (r.success) {
      float neg_one_f = -1.0f;
      double neg_one_d = -1.0;
      LIBC_DO_NOT_OPTIMIZE(neg_one_f, neg_one_d);
      EXPECT_FP_EQ(neg_one_f - 0x1.0p-50f, -0x1.000002p0f);
      EXPECT_FP_EQ(neg_one_d - 0x1.0p-100, -0x1.0000000000001p0);

      float neg_two_f = -2.0f;
      double neg_two_d = -2.0;
      LIBC_DO_NOT_OPTIMIZE_ROUNDING(neg_two_f, neg_two_d);
      EXPECT_FP_EQ(neg_two_f - 0x1.0p-50f, -0x1.000002p1f);
      EXPECT_FP_EQ(neg_two_d - 0x1.0p-100, -0x1.0000000000001p1);
    }
  }
}
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY && !LIBC_COMPILER_IS_MSVC
