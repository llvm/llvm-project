//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// MPFR unit tests for IEEE 754 binary16 conversions.
///
//===----------------------------------------------------------------------===//

#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/float16.h"
#include "src/__support/macros/properties/types.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"
#include "utils/MPFRWrapper/MPCommon.h"

namespace mpfr = LIBC_NAMESPACE::testing::mpfr;
using MPFRNumber = mpfr::MPFRNumber;

static constexpr mpfr::RoundingMode ALL_MODES[] = {
    mpfr::RoundingMode::Nearest,
    mpfr::RoundingMode::Upward,
    mpfr::RoundingMode::Downward,
    mpfr::RoundingMode::TowardZero,
};

inline MPFRNumber mp128(double x) { return MPFRNumber(x, 128); }

// Verify that a strictly positive MPFR value lying strictly between adjacent
// binary16 magnitudes `lo_bits` and `hi_bits` (and its negation) rounds to the
// expected binary16 encoding in all four IEEE 754 rounding modes.
template <typename T>
void expect_signed_rounding(const MPFRNumber &pos_val, uint16_t lo_bits,
                            uint16_t hi_bits, bool away_in_nearest) {
  using Bits = LIBC_NAMESPACE::fputil::FPBits<T>;
  constexpr uint16_t SIGN_BIT = 0x8000U;

  for (mpfr::RoundingMode mode : ALL_MODES) {
    MPFRNumber pos = MPFRNumber(0.0, 128, mode).add(pos_val);
    MPFRNumber neg = MPFRNumber(0.0, 128, mode).sub(pos_val);

    uint16_t pos_exp = lo_bits;
    uint16_t neg_exp = static_cast<uint16_t>(lo_bits | SIGN_BIT);
    if (mode == mpfr::RoundingMode::Nearest) {
      if (away_in_nearest) {
        pos_exp = hi_bits;
        neg_exp = static_cast<uint16_t>(hi_bits | SIGN_BIT);
      }
    } else if (mode == mpfr::RoundingMode::Upward) {
      pos_exp = hi_bits;
    } else if (mode == mpfr::RoundingMode::Downward) {
      neg_exp = static_cast<uint16_t>(hi_bits | SIGN_BIT);
    }

    EXPECT_FP_EQ(Bits(pos_exp).get_val(), pos.as<T>());
    EXPECT_FP_EQ(Bits(neg_exp).get_val(), neg.as<T>());
  }
}

template <typename T> void check_special_values_and_round_trip() {
  using Bits = LIBC_NAMESPACE::fputil::FPBits<T>;

  // Exhaustive round-trip over all 65,536 binary16 encodings (covers ±0.0,
  // ±inf, ±NaN, all subnormals, and all normals) across all rounding modes.
  for (mpfr::RoundingMode mode : ALL_MODES) {
    for (uint32_t raw = 0; raw <= 0xffffU; ++raw) {
      Bits b(static_cast<uint16_t>(raw));
      T val = b.get_val();
      T round_tripped = MPFRNumber(val, 128, mode).as<T>();
      if (b.is_nan()) {
        EXPECT_TRUE(Bits(round_tripped).is_quiet_nan());
      } else {
        EXPECT_FP_EQ(val, round_tripped);
      }
    }
  }
}

template <typename T> void check_normal_rounding_and_no_double_rounding() {
  // Even-LSB midpoint (1.0 + 2^-11): exact tie stays at 1.0 (0x3c00);
  // +2^-60 above midpoint double-rounds via double but must round to 0x3c01.
  MPFRNumber even_mid = mp128(1.0).add(mp128(0x1.0p-11));
  expect_signed_rounding<T>(even_mid, 0x3c00U, 0x3c01U, false);
  expect_signed_rounding<T>(even_mid.add(mp128(0x1.0p-60)), 0x3c00U, 0x3c01U,
                            true);

  // Odd-LSB midpoint ((1.0 + 2^-10) + 2^-11): exact tie rounds to 0x3c02;
  // -2^-60 below midpoint double-rounds via double but must stay at 0x3c01.
  MPFRNumber odd_mid = mp128(1.0 + 0x1.0p-10).add(mp128(0x1.0p-11));
  expect_signed_rounding<T>(odd_mid, 0x3c01U, 0x3c02U, true);
  expect_signed_rounding<T>(odd_mid.sub(mp128(0x1.0p-60)), 0x3c01U, 0x3c02U,
                            false);

  // Tiny perturbation beyond double precision above an exact normal.
  expect_signed_rounding<T>(mp128(1.0).add(mp128(0x1.0p-60)), 0x3c00U, 0x3c01U,
                            false);

  // Normal exponent-increment carry: (2.0 - 2^-10) + 2^-11 + 2^-60 -> 2.0.
  MPFRNumber exp_carry =
      mp128(2.0 - 0x1.0p-10).add(mp128(0x1.0p-11)).add(mp128(0x1.0p-60));
  expect_signed_rounding<T>(exp_carry, 0x3fffU, 0x4000U, true);
}

template <typename T> void check_subnormal_and_underflow_boundaries() {
  using Bits = LIBC_NAMESPACE::fputil::FPBits<T>;

  // Boundary between unbiased_exp < -25 (2^-25 - 2^-80) and unbiased_exp == -25
  // (exact even-LSB tie 2^-25, and +2^-80 double-rounding case).
  MPFRNumber sub_mid = mp128(0x1.0p-25);
  MPFRNumber sub_eps = mp128(0x1.0p-80);
  expect_signed_rounding<T>(sub_mid.sub(sub_eps), 0x0000U, 0x0001U, false);
  expect_signed_rounding<T>(sub_mid, 0x0000U, 0x0001U, false);
  expect_signed_rounding<T>(sub_mid.add(sub_eps), 0x0000U, 0x0001U, true);

  // Subnormal odd-LSB midpoint (3 * 2^-25): exact tie and -2^-80 below tie.
  MPFRNumber odd_sub_mid = mp128(0x1.8p-24);
  expect_signed_rounding<T>(odd_sub_mid, 0x0001U, 0x0002U, true);
  expect_signed_rounding<T>(odd_sub_mid.sub(sub_eps), 0x0001U, 0x0002U, false);

  // Subnormal-to-normal carry boundary (max_subnormal + 2^-25): exact tie
  // carries into min_normal (0x0400); -2^-80 below tie stays max_subnormal.
  MPFRNumber carry_mid = mp128(0x1.ff8p-15).add(sub_mid);
  expect_signed_rounding<T>(carry_mid, 0x03ffU, 0x0400U, true);
  expect_signed_rounding<T>(carry_mid.sub(sub_eps), 0x03ffU, 0x0400U, false);

  // Low-precision MPFR input (prec < 12) exercises the 12-bit scaling floor.
  for (mpfr::RoundingMode mode : ALL_MODES) {
    EXPECT_FP_EQ(Bits(uint16_t(0x03e0U)).get_val(),
                 MPFRNumber(0x1.f0p-15, /*precision=*/8, mode).as<T>());
    EXPECT_FP_EQ(Bits(uint16_t(0x83e0U)).get_val(),
                 MPFRNumber(-0x1.f0p-15, /*precision=*/8, mode).as<T>());
  }
}

template <typename T> void check_overflow_boundaries() {
  // Early overflow path (unbiased_exp == 16 > 15): 2^16 = 65536.
  expect_signed_rounding<T>(mp128(65536.0), 0x7bffU, 0x7c00U, true);

  // Normal-range overflow midpoint (unbiased_exp == 15): max_normal + 16 =
  // 65520 (exact odd-LSB tie) and -2^-40 below tie (double-rounding hazard).
  MPFRNumber ovf_mid = mp128(65520.0);
  expect_signed_rounding<T>(ovf_mid, 0x7bffU, 0x7c00U, true);
  expect_signed_rounding<T>(ovf_mid.sub(mp128(0x1.0p-40)), 0x7bffU, 0x7c00U,
                            false);
}

using Float16 = LIBC_NAMESPACE::fputil::Float16;

TEST(LlvmLibcFloat16MPFRTest, SpecialValuesAndRoundTrip) {
#ifdef LIBC_TYPES_HAS_FLOAT16
  check_special_values_and_round_trip<float16>();
#endif
  check_special_values_and_round_trip<Float16>();
}

TEST(LlvmLibcFloat16MPFRTest, NormalRoundingAndNoDoubleRounding) {
#ifdef LIBC_TYPES_HAS_FLOAT16
  check_normal_rounding_and_no_double_rounding<float16>();
#endif
  check_normal_rounding_and_no_double_rounding<Float16>();
}

TEST(LlvmLibcFloat16MPFRTest, SubnormalAndUnderflowBoundaries) {
#ifdef LIBC_TYPES_HAS_FLOAT16
  check_subnormal_and_underflow_boundaries<float16>();
#endif
  check_subnormal_and_underflow_boundaries<Float16>();
}

TEST(LlvmLibcFloat16MPFRTest, OverflowBoundaries) {
#ifdef LIBC_TYPES_HAS_FLOAT16
  check_overflow_boundaries<float16>();
#endif
  check_overflow_boundaries<Float16>();
}
