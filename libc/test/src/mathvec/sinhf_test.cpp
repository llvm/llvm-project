//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unit tests for single-precision SIMD sinh.
///
//===----------------------------------------------------------------------===//

#include "hdr/math_macros.h"
#include "src/__support/CPP/simd.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/math/sinhf.h"
#include "src/mathvec/sinhf.h"
#include "test/UnitTest/SIMDMatcher.h"
#include "test/UnitTest/Test.h"
#include "test/src/mathvec/UnitTestWrappers.h"

#include "hdr/stdint_proxy.h"

using LlvmLibcVecSinhfTest = LIBC_NAMESPACE::testing::FPTest<float>;

using SinhfOp =
    LIBC_NAMESPACE::testing::mathvec::UnaryOp<float, LIBC_NAMESPACE::sinhf,
                                              LIBC_NAMESPACE::sinhf>;
using LIBC_NAMESPACE::cpp::splat;
using LIBC_NAMESPACE::testing::mathvec::wrap_ref;
using LIBC_NAMESPACE::testing::mathvec::wrap_vector;

TEST_F(LlvmLibcVecSinhfTest, SpecialNumbers) {
  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<SinhfOp>(aNaN));

  EXPECT_SIMD_EQ(splat(inf), wrap_vector<SinhfOp>(inf));

  EXPECT_SIMD_EQ(splat(neg_inf), wrap_vector<SinhfOp>(neg_inf));

  EXPECT_SIMD_EQ(splat(0.0f), wrap_vector<SinhfOp>(0.0f));
}

TEST_F(LlvmLibcVecSinhfTest, Overflow) {
  float x = FPBits(0x7f7fffffU).get_val();
  EXPECT_SIMD_EQ(wrap_ref<SinhfOp>(x, -x), wrap_vector<SinhfOp>(x, -x));

  x = FPBits(0x42cffff8U).get_val();
  EXPECT_SIMD_EQ(wrap_ref<SinhfOp>(x, -x), wrap_vector<SinhfOp>(x, -x));

  x = FPBits(0x42d00008U).get_val();
  EXPECT_SIMD_EQ(wrap_ref<SinhfOp>(x, -x), wrap_vector<SinhfOp>(x, -x));
}

TEST_F(LlvmLibcVecSinhfTest, ExceptionalValues) {
  float x = FPBits(0x3a12'85ffU).get_val();
  EXPECT_SIMD_EQ(wrap_ref<SinhfOp>(x, -x), wrap_vector<SinhfOp>(x, -x));
}

TEST_F(LlvmLibcVecSinhfTest, FastPathBoundariesInMixedLanes) {
  constexpr float FAST = 0.5f;
  const float inputs[] = {
      -0.0f,           inf,
      neg_inf,         aNaN,
      -0x1p-149f,      0x1p-26f,
      0x1.000002p-26f, 0x1.4p-4f,
      0x1.400002p-4f,  0x1.65a9f6p+6f,
      -0x1.65a9f6p+6f, 0x1.65a9f8p+6f,
      -0x1.65a9f8p+6f, 90.0f,
      -90.0f,
  };
  constexpr size_t LANES =
      LIBC_NAMESPACE::cpp::internal::native_vector_size<float>;
  for (size_t lane = 0; lane < LANES; ++lane) {
    for (float x : inputs) {
      EXPECT_SIMD_EQ(wrap_ref<SinhfOp>(FAST, x, lane),
                     wrap_vector<SinhfOp>(FAST, x, lane));
      EXPECT_SIMD_EQ(wrap_ref<SinhfOp>(x, FAST, lane),
                     wrap_vector<SinhfOp>(x, FAST, lane));
    }
  }
}

TEST_F(LlvmLibcVecSinhfTest, InFloatRange) {
  TEST_MATHVEC_FLOAT_RANGE(SinhfOp);
}
