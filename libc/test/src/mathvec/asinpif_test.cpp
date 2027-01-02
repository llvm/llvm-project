//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unit tests for single-precision SIMD asinpi.
///
//===----------------------------------------------------------------------===//

#include "hdr/math_macros.h"
#include "src/__support/CPP/simd.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/math/asinpif.h"
#include "src/mathvec/asinpif.h"
#include "test/UnitTest/SIMDMatcher.h"
#include "test/UnitTest/Test.h"
#include "test/src/mathvec/UnitTestWrappers.h"

#include "hdr/stdint_proxy.h"

using LlvmLibcVecAsinpifTest = LIBC_NAMESPACE::testing::FPTest<float>;

using AsinpifOp =
    LIBC_NAMESPACE::testing::mathvec::UnaryOp<float, LIBC_NAMESPACE::asinpif,
                                              LIBC_NAMESPACE::asinpif>;
using LIBC_NAMESPACE::cpp::splat;
using LIBC_NAMESPACE::testing::mathvec::wrap_ref;
using LIBC_NAMESPACE::testing::mathvec::wrap_vector;

TEST_F(LlvmLibcVecAsinpifTest, SpecialNumbers) {
  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AsinpifOp>(aNaN));

  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AsinpifOp>(inf));

  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AsinpifOp>(neg_inf));

  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AsinpifOp>(2.0f));

  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AsinpifOp>(-2.0f));

  EXPECT_SIMD_EQ(splat(0.0f), wrap_vector<AsinpifOp>(0.0f));

  EXPECT_SIMD_EQ(splat(-0.0f), wrap_vector<AsinpifOp>(-0.0f));

  EXPECT_SIMD_EQ(splat(0.5f), wrap_vector<AsinpifOp>(1.0f));

  EXPECT_SIMD_EQ(splat(-0.5f), wrap_vector<AsinpifOp>(-1.0f));
}

TEST_F(LlvmLibcVecAsinpifTest, QuietNaNLanes) {
  const float q = FPBits(0x7fc00001U).get_val();
  const float n = FPBits(0xffc12345U).get_val();
  auto y = wrap_vector<AsinpifOp>(q, n);
  for (size_t i = 0; i < sizeof(y) / sizeof(float); ++i)
    EXPECT_EQ(FPBits(y[i]).uintval(), i == 0 ? 0xffc12345U : 0x7fc00001U);
  EXPECT_SIMD_EQ(wrap_ref<AsinpifOp>(q, 0.5f), wrap_vector<AsinpifOp>(q, 0.5f));
}

TEST_F(LlvmLibcVecAsinpifTest, MixedReductionBoundaries) {
  constexpr float inputs[] = {0x1p-149f,       0x1.fffffep-29f, 0x1p-28f,
                              0x1.000002p-28f, 0x1.fffffep-2f,  0.5f,
                              0x1.000002p-1f,  0x1.fffffep-1f,  0x1.000002p0f};
  for (float x : inputs) {
    EXPECT_SIMD_EQ(wrap_ref<AsinpifOp>(x, -1.0f),
                   wrap_vector<AsinpifOp>(x, -1.0f));
    EXPECT_SIMD_EQ(wrap_ref<AsinpifOp>(-x, 0.25f),
                   wrap_vector<AsinpifOp>(-x, 0.25f));
  }
}

TEST_F(LlvmLibcVecAsinpifTest, RoundingBoundaryRepair) {
  EXPECT_SIMD_EQ(wrap_ref<AsinpifOp>(0x1.28039p-1f, -0x1.34a32cp-4f),
                 wrap_vector<AsinpifOp>(0x1.28039p-1f, -0x1.34a32cp-4f));
}

TEST_F(LlvmLibcVecAsinpifTest, InFloatRange) {
  TEST_MATHVEC_FLOAT_RANGE(AsinpifOp);
}
