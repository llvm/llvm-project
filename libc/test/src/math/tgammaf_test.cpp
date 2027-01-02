//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// MPFR test for the tgammaf function.
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/is_integer.h"
#include "src/math/tgammaf.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

using LlvmLibcTgammafTest = LIBC_NAMESPACE::testing::FPTest<float>;

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;

TEST_F(LlvmLibcTgammafTest, TrickyInputs) {
  constexpr uint32_t INPUTS[] = {
      // Hard-to-round inputs
      0x27DE86A9, // 0x1.bd0d52p-48
      0x27E05475, // 0x1.c0a8eap-48
      0x3C7BB570, // 0x1.f76aep-7
      0x3F843A64, // 0x1.0874c8p0
      0x41E886D1, // 0x1.d10da2p4
      0x41EE77FE, // 0x1.dceffcp4
      0xB63BEFB3, // -0x1.77df66p-19
      0xBD99DA31, // -0x1.33b462p-4
      0xBF54C45A, // -0x1.a988b4p-1
      0xC067D177, // -0x1.cfa2eep1

      // Range boundaries
      0x00200000, // 0x1p-128
      0x00200001, // 0x1.000008p-128
      0x80200000, // -0x1p-128
      0x80200001, // -0x1.000008p-128
      0x367FFFFF, // 0x1.fffffep-19
      0x36800000, // 0x1p-18
      0xB67FFFFF, // -0x1.fffffep-19
      0xB6800000, // -0x1p-18
      0x420C290F, // 0x1.18521ep5
      0x420C2910, // 0x1.18522p5
      0xC2240001, // -0x1.480002p5
      0xC227FFFF, // -0x1.4ffffep5
      0xC2280001, // -0x1.500002p5
  };
  for (uint32_t v : INPUTS) {
    float x = FPBits(v).get_val();
    EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Tgamma, x,
                                   LIBC_NAMESPACE::tgammaf(x), 0.5);
  }
}

TEST_F(LlvmLibcTgammafTest, PositiveIntegers) {
  for (int n = 1; n <= 36; ++n) {
    float x = static_cast<float>(n);
    EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Tgamma, x,
                                   LIBC_NAMESPACE::tgammaf(x), 0.5);
  }
}

TEST_F(LlvmLibcTgammafTest, NearNegativeIntegers) {
  for (int n = 1; n <= 42; ++n) {
    uint32_t v = FPBits(static_cast<float>(-n)).uintval();
    float above = FPBits(v - 1).get_val();
    float below = FPBits(v + 1).get_val();
    EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Tgamma, above,
                                   LIBC_NAMESPACE::tgammaf(above), 0.5);
    EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Tgamma, below,
                                   LIBC_NAMESPACE::tgammaf(below), 0.5);
  }
}

TEST_F(LlvmLibcTgammafTest, InFloatRange) {
  constexpr uint32_t COUNT = 12'345;
  constexpr uint32_t START = 0x00000001; // 0x1p-149
  constexpr uint32_t STOP = 0x42300000;  // 0x1.6p5 = 44.0
  constexpr uint32_t STEP = (STOP - START) / COUNT;
  for (uint32_t i = 0, v = START; i <= COUNT; ++i, v += STEP) {
    float x = FPBits(v).get_val();
    EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Tgamma, x,
                                   LIBC_NAMESPACE::tgammaf(x), 0.5);
    // Negative integers are poles.
    if (LIBC_NAMESPACE::fputil::is_integer(x))
      continue;
    EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Tgamma, -x,
                                   LIBC_NAMESPACE::tgammaf(-x), 0.5);
  }
}
