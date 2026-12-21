//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for hypot.
///
//===----------------------------------------------------------------------===//

#include "HypotTest.h"

#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/math/hypot.h"

using LlvmLibcHypotTest = HypotTestTemplate<double>;

TEST_F(LlvmLibcHypotTest, SpecialNumbers) {
  test_special_numbers(&LIBC_NAMESPACE::hypot);

#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
  // Test denormal inputs.
  EXPECT_FP_EQ(
      0x0.c0bf7399534e3p-1022,
      LIBC_NAMESPACE::hypot(0x0.2c2671b3c16b3p-1022, 0x0.bb9f8fecba9adp-1022));
  EXPECT_FP_EQ(
      0x1.6a09e667f3bcbp-1022,
      LIBC_NAMESPACE::hypot(0x0.fffffffffffffp-1022, 0x0.fffffffffffffp-1022));
  EXPECT_FP_EQ(
      0x0.bffffb1b06483p-1022,
      LIBC_NAMESPACE::hypot(0x0.603e52daf0bfdp-1022, -0x0.a622d0a9a433bp-1022));

  // Subnormal inputs whose exact hypot is just below min_normal (2^-1022):
  // - b_lo = 70'000'000 * 2^-1074: rounds to min_normal in subnormal 52-bit
  //   FE_TONEAREST, but stays < min_normal in 53-bit unbounded rounding, so
  //   FE_UNDERFLOW is raised in BOTH boundary modes.
  // - b_hi = 90'000'000 * 2^-1074: reaches min_normal in 53-bit unbounded
  //   FE_TONEAREST, so FE_UNDERFLOW is raised ONLY in BEFORE_ROUNDING mode.
  const double b_lo =
      LIBC_NAMESPACE::fputil::FPBits<double>(uint64_t(70'000'000)).get_val();
  const double b_hi =
      LIBC_NAMESPACE::fputil::FPBits<double>(uint64_t(90'000'000)).get_val();

#ifndef LIBC_MATH_HAS_NO_EXCEPT
  constexpr int IEEE_EXCEPT =
      FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;
#endif // !LIBC_MATH_HAS_NO_EXCEPT

  LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
  EXPECT_FP_EQ(min_normal, LIBC_NAMESPACE::hypot(max_denormal, b_lo));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (math_errhandling & MATH_ERREXCEPT) {
    EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
              FE_UNDERFLOW | FE_INEXACT);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

  LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
  EXPECT_FP_EQ(min_normal, LIBC_NAMESPACE::hypot(max_denormal, b_hi));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
  if (math_errhandling & MATH_ERREXCEPT) {
    int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                           ? FE_INEXACT
                           : (FE_UNDERFLOW | FE_INEXACT);
    EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), expected_exc);
  }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
  // Under FE_UPWARD, exact hypot(max_denormal, 0x0.0000005a82799p-1022) is
  // strictly below min_normal even though intermediate r_hi rounds above 1.0
  // (0x1.0000000000001p+0). One ULP higher (0x0.0000005a8279ap-1022) exceeds
  // min_normal and never underflows.
  {
    LIBC_NAMESPACE::fputil::testing::ForceRoundingMode rounding(
        LIBC_NAMESPACE::fputil::testing::RoundingMode::Upward);
    if (rounding.success) {
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(min_normal, LIBC_NAMESPACE::hypot(max_denormal,
                                                     0x0.0000005a82799p-1022));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      if (math_errhandling & MATH_ERREXCEPT) {
        int expected_exc = LIBC_NAMESPACE::fputil::UNDERFLOW_AFTER_ROUNDING
                               ? FE_INEXACT
                               : (FE_UNDERFLOW | FE_INEXACT);
        EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                  expected_exc);
      }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      EXPECT_FP_EQ(
          0x1.0000000000001p-1022,
          LIBC_NAMESPACE::hypot(max_denormal, 0x0.0000005a8279ap-1022));
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      if (math_errhandling & MATH_ERREXCEPT) {
        EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), FE_INEXACT);
      }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    }
  }
#endif // !LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#endif // LIBC_MATH_HAS_SKIP_ACCURATE_PASS
}
