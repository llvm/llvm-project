//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unit tests for single-precision SIMD atan.
///
//===----------------------------------------------------------------------===//

#include "hdr/math_macros.h"
#include "src/__support/CPP/simd.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/math/atanf.h"
#include "src/mathvec/atanf.h"
#include "test/UnitTest/SIMDMatcher.h"
#include "test/UnitTest/Test.h"
#include "test/src/mathvec/UnitTestWrappers.h"

#include "hdr/stdint_proxy.h"

using LlvmLibcVecAtanfTest = LIBC_NAMESPACE::testing::FPTest<float>;

using AtanfOp =
    LIBC_NAMESPACE::testing::mathvec::UnaryOp<float, LIBC_NAMESPACE::atanf,
                                              LIBC_NAMESPACE::atanf>;
using LIBC_NAMESPACE::cpp::splat;
using LIBC_NAMESPACE::testing::mathvec::wrap_ref;
using LIBC_NAMESPACE::testing::mathvec::wrap_vector;

TEST_F(LlvmLibcVecAtanfTest, SpecialNumbers) {
  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AtanfOp>(aNaN));

  EXPECT_SIMD_EQ(splat(0x1.921fb6p0), wrap_vector<AtanfOp>(inf));

  EXPECT_SIMD_EQ(splat(-0x1.921fb6p0), wrap_vector<AtanfOp>(neg_inf));

  EXPECT_SIMD_EQ(splat(0.0f), wrap_vector<AtanfOp>(0.0f));
}

TEST_F(LlvmLibcVecAtanfTest, SpecificBitPatterns) {
  constexpr int N = 18;
  constexpr uint32_t INPUTS[N] = {
      0x0000'0001U, // Smallest subnormal.
      0x0000'0000U, // Both signs are exercised below.
      0x3ed4'13cbU, // Neighbors of tan(pi/8).
      0x3ed4'13ccU, 0x3ed4'13cdU,
      0x401a'8279U, // Neighbors of tan(3*pi/8).
      0x401a'827aU, 0x401a'827bU,
      0x3d8d'6b23U, // x = 0x1.1ad646p-4f
      0x3dbb'6ac7U, // x = 0x1.76d58ep-4f
      0x3fee'fcfbU, // x = 0x1.ddf9f6p+0f
      0x3ffe'2ec1U, // x = 0x1.fc5d82p+0f
      0xbd8d'6b23U, // x = -0x1.1ad646p-4f
      0xbdbb'6ac7U, // x = -0x1.76d58ep-4f
      0xbfee'fcfbU, // x = -0x1.ddf9f6p+0f
      0xbffe'2ec1U, // x = -0x1.fc5d82p+0
      0x7f80'0000U, // x = +Inf
      0xff80'0000U, // x = -Inf
  };

  for (int i = 0; i < N; ++i) {
    float x = FPBits(INPUTS[i]).get_val();
    EXPECT_SIMD_EQ(wrap_ref<AtanfOp>(x, -x), wrap_vector<AtanfOp>(x, -x));
  }
}

TEST_F(LlvmLibcVecAtanfTest, ReductionBoundaries) {
  constexpr uint32_t INPUTS[] = {
      0x007f'ffffU, 0x0080'0000U, 0x397f'ffffU, 0x3980'0000U,
      0x3980'0001U, 0x3a27'ba3bU, 0x3ad6'37faU, 0x3b7c'1bc9U,
      0x4b7f'ffffU, 0x4b80'0000U, 0x4b80'0001U, 0x4c70'0516U,
      0x4c70'0517U, 0x4c70'0518U, 0x4c70'0519U, 0x7f7f'ffffU,
  };
  for (uint32_t bits : INPUTS) {
    float x = FPBits(bits).get_val();
    EXPECT_SIMD_EQ(wrap_ref<AtanfOp>(x, -x), wrap_vector<AtanfOp>(x, -x));
    EXPECT_SIMD_EQ(wrap_ref<AtanfOp>(0.75f, -x),
                   wrap_vector<AtanfOp>(0.75f, -x));
    EXPECT_SIMD_EQ(wrap_ref<AtanfOp>(x, -1.5f), wrap_vector<AtanfOp>(x, -1.5f));
  }
}

TEST_F(LlvmLibcVecAtanfTest, InFloatRange) {
  TEST_MATHVEC_FLOAT_RANGE(AtanfOp);
}
