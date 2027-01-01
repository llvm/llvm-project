//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unit tests for single-precision SIMD asinh.
///
//===----------------------------------------------------------------------===//

#include "hdr/math_macros.h"
#include "src/__support/CPP/simd.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/math/asinhf.h"
#include "src/mathvec/asinhf.h"
#include "test/UnitTest/SIMDMatcher.h"
#include "test/UnitTest/Test.h"
#include "test/src/mathvec/UnitTestWrappers.h"

#include "hdr/stdint_proxy.h"

using LlvmLibcVecAsinhfTest = LIBC_NAMESPACE::testing::FPTest<float>;

using AsinhfOp =
    LIBC_NAMESPACE::testing::mathvec::UnaryOp<float, LIBC_NAMESPACE::asinhf,
                                              LIBC_NAMESPACE::asinhf>;
using LIBC_NAMESPACE::cpp::splat;
using LIBC_NAMESPACE::testing::mathvec::wrap_ref;
using LIBC_NAMESPACE::testing::mathvec::wrap_vector;

TEST_F(LlvmLibcVecAsinhfTest, SpecialNumbers) {
  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<AsinhfOp>(aNaN));

  EXPECT_SIMD_EQ(splat(inf), wrap_vector<AsinhfOp>(inf));

  EXPECT_SIMD_EQ(splat(neg_inf), wrap_vector<AsinhfOp>(neg_inf));

  EXPECT_SIMD_EQ(splat(0.0f), wrap_vector<AsinhfOp>(0.0f));
}

TEST_F(LlvmLibcVecAsinhfTest, SpecificBitPatterns) {
  constexpr int N = 17;
  constexpr uint32_t INPUTS[N] = {
      0x45abaf26, // |x| = 0x1.575e4cp12f
      0x45e19b90, // |x| = 0x1.c3372p12f
      0x49d29048, // |x| = 0x1.a5209p20f
      0x4bdd65a5, // |x| = 0x1.bacb4ap24f
      0x4c803f2c, // |x| = 0x1.007e58p26f
      0x4f8ffb03, // |x| = 0x1.1ff606p32f
      0x58719e31, // |x| = 0x1.e33c62p49f
      0x5c569e88, // |x| = 0x1.ad3d1p57f
      0x5e68984e, // |x| = 0x1.d1309cp61f
      0x62f7a05a, // |x| = 0x1.ef40b4p70f
      0x655890d3, // |x| = 0x1.b121a6p75f
      0x65de7ca6, // |x| = 0x1.bcf94cp76f
      0x6eb1a8ec, // |x| = 0x1.6351d8p94f
      0x71699003, // |x| = 0x1.d32006p99f
      0x76be09de, // |x| = 0x1.7c13bcp110f
      0x7967ec37, // |x| = 0x1.cfd86ep115f
      0x7997f30a, // |x| = 0x1.2fe614p116f
  };

  for (int i = 0; i < N; ++i) {
    float x = FPBits(INPUTS[i]).get_val();
    EXPECT_SIMD_EQ(wrap_ref<AsinhfOp>(x, -x), wrap_vector<AsinhfOp>(x, -x));
  }
}

TEST_F(LlvmLibcVecAsinhfTest, LargeFiniteAndMixedLanes) {
  constexpr uint32_t LARGE[] = {0x4b800000, 0x655890d3, 0x7f7fffff};
  const float CONTROLS[] = {FPBits(0x4b7fffffU).get_val(), -0.0f, inf, aNaN};
  for (uint32_t bits : LARGE) {
    float x = FPBits(bits).get_val();
    for (size_t lane = 0;
         lane < LIBC_NAMESPACE::cpp::internal::native_vector_size<float>;
         ++lane) {
      EXPECT_SIMD_EQ(wrap_ref<AsinhfOp>(x, -x, lane),
                     wrap_vector<AsinhfOp>(x, -x, lane));
      for (float control : CONTROLS)
        EXPECT_SIMD_EQ(wrap_ref<AsinhfOp>(x, control, lane),
                       wrap_vector<AsinhfOp>(x, control, lane));
    }
  }
}

TEST_F(LlvmLibcVecAsinhfTest, LogRoundingMidpointsInMixedLanes) {
  // The first input rounds incorrectly if the SSE cubic log is used without
  // its midpoint guard. The other two come from the midpoint replay and
  // exercise the accepted and rejected sides of the guard, respectively.
  constexpr uint32_t INPUTS[] = {0x3e10ce2a, 0x3e629a26, 0x3f578e57};
  constexpr float CONTROL = 1.0f;
  constexpr size_t LANES =
      LIBC_NAMESPACE::cpp::internal::native_vector_size<float>;
  for (uint32_t bits : INPUTS) {
    const float x = FPBits(bits).get_val();
    for (size_t lane = 0; lane < LANES; ++lane) {
      EXPECT_SIMD_EQ(wrap_ref<AsinhfOp>(CONTROL, x, lane),
                     wrap_vector<AsinhfOp>(CONTROL, x, lane));
      EXPECT_SIMD_EQ(wrap_ref<AsinhfOp>(CONTROL, -x, lane),
                     wrap_vector<AsinhfOp>(CONTROL, -x, lane));
    }
  }
}

TEST_F(LlvmLibcVecAsinhfTest, InFloatRange) {
  TEST_MATHVEC_FLOAT_RANGE(AsinhfOp);
}
