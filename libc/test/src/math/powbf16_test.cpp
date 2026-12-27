//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Exhaustive test for powbf16
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/bfloat16.h"
#include "src/math/powbf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

using LlvmLibcPowbf16Test = LIBC_NAMESPACE::testing::FPTest<bfloat16>;

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;

DECLARE_SPECIAL_CONSTANTS(bfloat16);

TEST_F(LlvmLibcPowbf16Test, AllInputs) {
  constexpr bfloat16 EXPONENTS[] = {
      min_normal,     bfloat16(-20000), bfloat16(-1000), bfloat16(-270),
      bfloat16(-135), bfloat16(-128),   bfloat16(-100),  bfloat16(-10),
      bfloat16(-7),   bfloat16(-5),     bfloat16(-4),    bfloat16(-3),
      bfloat16(-2),   bfloat16(-1),     bfloat16(0),     bfloat16(1),
      bfloat16(2),    bfloat16(3),      bfloat16(4),     bfloat16(5),
      bfloat16(7),    bfloat16(10),     bfloat16(100),   bfloat16(128),
      bfloat16(135),  bfloat16(270),    bfloat16(1000),  bfloat16(20000),
      max_normal};
  for (uint32_t bits = 0; bits <= 0xFFFFU; ++bits) {
    bfloat16 x = FPBits(static_cast<uint16_t>(bits)).get_val();
    for (bfloat16 y : EXPONENTS) {
      mpfr::BinaryInput<bfloat16> input{x, y};
      ASSERT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Pow, input,
                                     LIBC_NAMESPACE::powbf16(x, y), 0.5);
    }
  }
}
