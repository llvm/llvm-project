//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unit tests for single-precision SIMD acospi.
///
//===----------------------------------------------------------------------===//

#include "hdr/math_macros.h"
#include "src/__support/CPP/simd.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/math/acospif.h"
#include "src/mathvec/acospif.h"
#include "test/UnitTest/SIMDMatcher.h"
#include "test/UnitTest/Test.h"
#include "test/src/mathvec/UnitTestWrappers.h"

#include "hdr/stdint_proxy.h"

using LlvmLibcVecAcospifTest = LIBC_NAMESPACE::testing::FPTest<float>;

using AcospifOp =
    LIBC_NAMESPACE::testing::mathvec::UnaryOp<float, LIBC_NAMESPACE::acospif,
                                              LIBC_NAMESPACE::acospif>;
using LIBC_NAMESPACE::cpp::splat;
using LIBC_NAMESPACE::testing::mathvec::wrap_ref;
using LIBC_NAMESPACE::testing::mathvec::wrap_vector;

TEST_F(LlvmLibcVecAcospifTest, SpecialNumbers) {
  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AcospifOp>(aNaN));

  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AcospifOp>(inf));

  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AcospifOp>(neg_inf));

  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AcospifOp>(2.0f));

  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AcospifOp>(-2.0f));

  EXPECT_SIMD_EQ(splat(0.5f), wrap_vector<AcospifOp>(0.0f));

  EXPECT_SIMD_EQ(splat(0.5f), wrap_vector<AcospifOp>(-0.0f));

  EXPECT_SIMD_EQ(splat(0.0f), wrap_vector<AcospifOp>(1.0f));

  EXPECT_SIMD_EQ(splat(1.0f), wrap_vector<AcospifOp>(-1.0f));
}

TEST_F(LlvmLibcVecAcospifTest, QuietNaNLanes) {
  const float q = FPBits(0x7fc00001U).get_val();
  const float n = FPBits(0xffc12345U).get_val();
  auto y = wrap_vector<AcospifOp>(q, n);
  for (size_t i = 0; i < sizeof(y) / sizeof(float); ++i)
    EXPECT_EQ(FPBits(y[i]).uintval(), i == 0 ? 0xffc12345U : 0x7fc00001U);
  EXPECT_SIMD_EQ(wrap_ref<AcospifOp>(q, 0.5f), wrap_vector<AcospifOp>(q, 0.5f));
}

TEST_F(LlvmLibcVecAcospifTest, MixedReductionBoundaries) {
  constexpr float inputs[] = {0x1.fffffep-26f, 0x1p-25f, 0x1.000002p-25f,
                              0x1.fffffep-2f,  0.5f,     0x1.000002p-1f,
                              0x1.fffffep-1f,  1.0f,     0x1.000002p0f};
  for (float x : inputs) {
    EXPECT_SIMD_EQ(wrap_ref<AcospifOp>(x, -1.0f),
                   wrap_vector<AcospifOp>(x, -1.0f));
    EXPECT_SIMD_EQ(wrap_ref<AcospifOp>(-x, 0.25f),
                   wrap_vector<AcospifOp>(-x, 0.25f));
  }
}

TEST_F(LlvmLibcVecAcospifTest, RoundingBoundaryRepair) {
  EXPECT_SIMD_EQ(wrap_ref<AcospifOp>(0x1.961e1p-1f, -0x1.519926p-1f),
                 wrap_vector<AcospifOp>(0x1.961e1p-1f, -0x1.519926p-1f));
}

TEST_F(LlvmLibcVecAcospifTest, InFloatRange) {
  TEST_MATHVEC_FLOAT_RANGE(AcospifOp);
}
