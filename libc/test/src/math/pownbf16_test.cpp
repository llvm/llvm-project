//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Exhaustive test for pownbf16
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/math/pownbf16.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPFRUtils.h"

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;

using LlvmLibcPownbf16Test = LIBC_NAMESPACE::testing::FPTest<bfloat16>;

TEST_F(LlvmLibcPownbf16Test, AllInputs) {
  constexpr intmax_t EXPONENTS[] = {
      INTMAX_MIN, -20000, -1000, -270, -135, -128, -100, -10,   -7,        -5,
      -4,         -3,     -2,    -1,   0,    1,    2,    3,     4,         5,
      7,          10,     100,   128,  135,  270,  1000, 20000, INTMAX_MAX};

  for (uint32_t bits = 0; bits <= 0xFFFFU; ++bits) {
    bfloat16 x = FPBits(static_cast<uint16_t>(bits)).get_val();
    for (intmax_t n : EXPONENTS) {
      mpfr::BinaryInputFloatInt<bfloat16, intmax_t> input{x, n};
      ASSERT_MPFR_MATCH_ALL_ROUNDING(mpfr::Operation::Pown, input,
                                     LIBC_NAMESPACE::pownbf16(x, n), 0.5);
    }
  }
}
