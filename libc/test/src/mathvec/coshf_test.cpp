//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unit tests for single-precision SIMD cosh.
///
//===----------------------------------------------------------------------===//

#include "hdr/math_macros.h"
#include "src/__support/CPP/simd.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/math/coshf.h"
#include "src/mathvec/coshf.h"
#include "test/UnitTest/SIMDMatcher.h"
#include "test/UnitTest/Test.h"
#include "test/src/mathvec/UnitTestWrappers.h"

#include "hdr/stdint_proxy.h"

using LlvmLibcVecCoshfTest = LIBC_NAMESPACE::testing::FPTest<float>;

using CoshfOp =
    LIBC_NAMESPACE::testing::mathvec::UnaryOp<float, LIBC_NAMESPACE::coshf,
                                              LIBC_NAMESPACE::coshf>;
using LIBC_NAMESPACE::cpp::splat;
using LIBC_NAMESPACE::testing::mathvec::wrap_ref;
using LIBC_NAMESPACE::testing::mathvec::wrap_vector;

TEST_F(LlvmLibcVecCoshfTest, SpecialNumbers) {
  EXPECT_SIMD_EQ(splat(aNaN), wrap_vector<CoshfOp>(aNaN));

  EXPECT_SIMD_EQ(splat(inf), wrap_vector<CoshfOp>(inf));

  EXPECT_SIMD_EQ(splat(inf), wrap_vector<CoshfOp>(neg_inf));

  EXPECT_SIMD_EQ(splat(1.0f), wrap_vector<CoshfOp>(0.0f));
}

TEST_F(LlvmLibcVecCoshfTest, Overflow) {
  float x = FPBits(0x7f7fffffU).get_val();
  EXPECT_SIMD_EQ(wrap_ref<CoshfOp>(x, -x), wrap_vector<CoshfOp>(x, -x));

  x = FPBits(0x42cffff8U).get_val();
  EXPECT_SIMD_EQ(wrap_ref<CoshfOp>(x, -x), wrap_vector<CoshfOp>(x, -x));

  x = FPBits(0x42d00008U).get_val();
  EXPECT_SIMD_EQ(wrap_ref<CoshfOp>(x, -x), wrap_vector<CoshfOp>(x, -x));
}

TEST_F(LlvmLibcVecCoshfTest, FastPathBoundariesInMixedLanes) {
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
      EXPECT_SIMD_EQ(wrap_ref<CoshfOp>(FAST, x, lane),
                     wrap_vector<CoshfOp>(FAST, x, lane));
      EXPECT_SIMD_EQ(wrap_ref<CoshfOp>(x, FAST, lane),
                     wrap_vector<CoshfOp>(x, FAST, lane));
    }
  }
}

TEST_F(LlvmLibcVecCoshfTest, RoundingToOneBoundary) {
  constexpr float CONTROL = 0.5f;
  constexpr size_t LANES =
      LIBC_NAMESPACE::cpp::internal::native_vector_size<float>;
  constexpr uint32_t LAST_ROUNDING_TO_ONE = 0x39b5'04f3U;
  for (uint32_t offset = 0; offset < 2; ++offset) {
    const float x = FPBits(LAST_ROUNDING_TO_ONE + offset).get_val();
    const float expected = FPBits(0x3f80'0000U + offset).get_val();
    EXPECT_SIMD_EQ(splat(expected), wrap_vector<CoshfOp>(x));
    for (size_t lane = 0; lane < LANES; ++lane) {
      auto ref = wrap_ref<CoshfOp>(CONTROL);
      ref[lane] = expected;
      EXPECT_SIMD_EQ(ref, wrap_vector<CoshfOp>(CONTROL, x, lane));
    }
  }
}

TEST_F(LlvmLibcVecCoshfTest, InFloatRange) {
  TEST_MATHVEC_FLOAT_RANGE(CoshfOp);
}
