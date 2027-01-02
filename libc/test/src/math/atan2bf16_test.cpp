//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the Unittests of the atan2bf16 function.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/bfloat16.h"
#include "src/__support/FPUtil/cast.h"
#include "src/math/atan2bf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

#ifdef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
#define TOLERANCE 1
#else
#define TOLERANCE 0
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS

using LlvmLibcAtan2Bf16Test = LIBC_NAMESPACE::testing::FPTest<bfloat16>;

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;

TEST_F(LlvmLibcAtan2Bf16Test, TrickyInputs) {
  using LIBC_NAMESPACE::fputil::cast;
  constexpr int N = 17;
  mpfr::BinaryInput<bfloat16> inputs[N] = {
      {cast<bfloat16>(0x1.0p0f), cast<bfloat16>(0x1.4p0f)},
      {cast<bfloat16>(0x1.2p0f), cast<bfloat16>(0x1.0p0f)},
      {cast<bfloat16>(-0x1.0p0f), cast<bfloat16>(0x1.2p0f)},
      {cast<bfloat16>(0x1.8p0f), cast<bfloat16>(0x1.0p0f)},
      {cast<bfloat16>(0x1.2p-2f), cast<bfloat16>(0x1.0p-2f)},
      {cast<bfloat16>(0x1.0p0f), cast<bfloat16>(0x1.0p0f)},
      {cast<bfloat16>(0x1.0p-1f), cast<bfloat16>(0x1.0p0f)},
      {cast<bfloat16>(0x1.0p0f), cast<bfloat16>(0x1.0p-1f)},
      {cast<bfloat16>(0x1.8p1f), cast<bfloat16>(0x1.0p0f)},
      {cast<bfloat16>(0x1.0p0f), cast<bfloat16>(0x1.4p1f)},
      {cast<bfloat16>(0x1.2p1f), cast<bfloat16>(0x1.0p-1f)},
      {cast<bfloat16>(0x1.0p-2f), cast<bfloat16>(0x1.0p0f)},
      {cast<bfloat16>(0x1.0p0f), cast<bfloat16>(0x1.0p-3f)},
      {cast<bfloat16>(0x1.4p0f), cast<bfloat16>(0x1.0p0f)},
      {cast<bfloat16>(0x1.0p0f), cast<bfloat16>(0x1.8p0f)},
      {cast<bfloat16>(0x1.0p-1f), cast<bfloat16>(0x1.0p-1f)},
      {cast<bfloat16>(0x1.2p0f), cast<bfloat16>(0x1.2p0f)},
  };

  for (int i = 0; i < N; ++i) {
    bfloat16 x = inputs[i].x;
    bfloat16 y = inputs[i].y;
    ASSERT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Atan2, inputs[i],
                                   LIBC_NAMESPACE::atan2bf16(x, y),
                                   TOLERANCE + 0.5);
    inputs[i].x = -inputs[i].x;
    ASSERT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Atan2, inputs[i],
                                   LIBC_NAMESPACE::atan2bf16(-x, y),
                                   TOLERANCE + 0.5);
    inputs[i].y = -inputs[i].y;
    ASSERT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Atan2, inputs[i],
                                   LIBC_NAMESPACE::atan2bf16(-x, -y),
                                   TOLERANCE + 0.5);
    inputs[i].x = -inputs[i].x;
    ASSERT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Atan2, inputs[i],
                                   LIBC_NAMESPACE::atan2bf16(x, -y),
                                   TOLERANCE + 0.5);
  }
}

TEST_F(LlvmLibcAtan2Bf16Test, ExhaustiveAroundXFail) {
  using FPBits = LIBC_NAMESPACE::fputil::FPBits<bfloat16>;

  bfloat16 x_fail = FPBits(uint16_t(0x3f84)).get_val();
  for (uint32_t yi = 0; yi <= 0xffff; ++yi) {
    bfloat16 y_val = FPBits(static_cast<uint16_t>(yi)).get_val();
    mpfr::BinaryInput<bfloat16> in{y_val, x_fail};
    EXPECT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Atan2, in,
                                   LIBC_NAMESPACE::atan2bf16(y_val, x_fail),
                                   0.5);
  }
}
