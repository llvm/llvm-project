//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Smoke test template for fma implementations.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_TEST_SRC_MATH_FMATEST_H
#define LLVM_LIBC_TEST_SRC_MATH_FMATEST_H

#include "src/__support/FPUtil/cast.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

template <typename OutType, typename InType = OutType>
class FmaTestTemplate : public LIBC_NAMESPACE::testing::FEnvSafeTest {

  struct OutConstants {
    DECLARE_SPECIAL_CONSTANTS(OutType)
  };

  struct InConstants {
    DECLARE_SPECIAL_CONSTANTS(InType)
  };

  using OutFPBits = typename OutConstants::FPBits;
  using OutStorageType = typename OutConstants::StorageType;
  using InFPBits = typename InConstants::FPBits;
  using InStorageType = typename InConstants::StorageType;

  static constexpr OutStorageType OUT_MIN_NORMAL_U =
      OutFPBits::min_normal().uintval();
  static constexpr InStorageType IN_MIN_NORMAL_U =
      InFPBits::min_normal().uintval();

  OutConstants out;
  InConstants in;

  const InType in_out_min_normal =
      LIBC_NAMESPACE::fputil::cast<InType>(out.min_normal);
  const InType in_out_min_denormal =
      LIBC_NAMESPACE::fputil::cast<InType>(out.min_denormal);

public:
  using FmaFunc = OutType (*)(InType, InType, InType);

  void test_special_numbers(FmaFunc func) {
    EXPECT_FP_EQ(out.zero, func(in.zero, in.zero, in.zero));
    EXPECT_FP_EQ(out.neg_zero, func(in.zero, in.neg_zero, in.neg_zero));
    EXPECT_FP_EQ(out.inf, func(in.inf, in.inf, in.zero));
    EXPECT_FP_EQ(out.neg_inf, func(in.neg_inf, in.inf, in.neg_inf));
    EXPECT_FP_EQ(out.aNaN, func(in.inf, in.zero, in.zero));
    EXPECT_FP_EQ(out.aNaN, func(in.inf, in.neg_inf, in.inf));
    EXPECT_FP_EQ(out.aNaN, func(in.aNaN, in.zero, in.inf));
    EXPECT_FP_EQ(out.aNaN, func(in.inf, in.neg_inf, in.aNaN));

    // Test underflow rounding up.
    EXPECT_FP_EQ(OutFPBits(OutStorageType(2)).get_val(),
                 func(InType(0.5), in_out_min_denormal, in_out_min_denormal));

    if constexpr (sizeof(OutType) < sizeof(InType)) {
      EXPECT_FP_EQ(out.zero,
                   func(InType(0.5), in.min_denormal, in.min_denormal));
    }

    // Test underflow rounding down.
    OutType v = OutFPBits(static_cast<OutStorageType>(OUT_MIN_NORMAL_U +
                                                      OutStorageType(1)))
                    .get_val();
    EXPECT_FP_EQ(v, func(InType(1) / InType(OUT_MIN_NORMAL_U << 1),
                         LIBC_NAMESPACE::fputil::cast<InType>(v),
                         in_out_min_normal));

    if constexpr (sizeof(OutType) < sizeof(InType)) {
      InFPBits tmp = InFPBits::one();
      tmp.set_biased_exponent(InFPBits::EXP_BIAS - InFPBits::FRACTION_LEN - 1);
      InType reciprocal_value = tmp.get_val();

      InType v = InFPBits(static_cast<InStorageType>(IN_MIN_NORMAL_U +
                                                     InStorageType(1)))
                     .get_val();
      EXPECT_FP_EQ(out.min_normal,
                   func(reciprocal_value, v, in_out_min_normal));
    }

    // Test overflow.
    InType in_z = LIBC_NAMESPACE::fputil::cast<InType>(out.max_normal);
    EXPECT_FP_EQ_ALL_ROUNDING(func(InType(-0.25), in_z, in_z),
                              func(InType(1.75), in_z, -in_z));

    // Exact cancellation. The rounding mode decides the sign of the zero, so
    // the inputs must not be known to the compiler.
    auto exact = [&](InType x, InType y, InType z) {
      return func(LIBC_NAMESPACE::testing::opaque(x),
                  LIBC_NAMESPACE::testing::opaque(y),
                  LIBC_NAMESPACE::testing::opaque(z));
    };
    EXPECT_FP_EQ_ROUNDING_NEAREST(
        out.zero, exact(InType(3.0), InType(5.0), InType(-15.0)));
    EXPECT_FP_EQ_ROUNDING_UPWARD(
        out.zero, exact(InType(3.0), InType(5.0), InType(-15.0)));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(
        out.zero, exact(InType(3.0), InType(5.0), InType(-15.0)));
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(
        out.neg_zero, exact(InType(3.0), InType(5.0), InType(-15.0)));

    EXPECT_FP_EQ_ROUNDING_NEAREST(
        out.zero, exact(InType(-3.0), InType(5.0), InType(15.0)));
    EXPECT_FP_EQ_ROUNDING_UPWARD(
        out.zero, exact(InType(-3.0), InType(5.0), InType(15.0)));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(
        out.zero, exact(InType(-3.0), InType(5.0), InType(15.0)));
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(
        out.neg_zero, exact(InType(-3.0), InType(5.0), InType(15.0)));

    // Underflow to zero with z = ±0.0. The non-zero product determines the
    // sign of an underflowed zero regardless of the sign of z.
    EXPECT_FP_EQ_ROUNDING_NEAREST(
        out.neg_zero, exact(in.min_normal, -in.min_normal, in.zero));
    EXPECT_FP_EQ_ROUNDING_UPWARD(out.neg_zero,
                                 exact(in.min_normal, -in.min_normal, in.zero));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(
        out.neg_zero, exact(in.min_normal, -in.min_normal, in.zero));
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(
        -out.min_denormal, exact(in.min_normal, -in.min_normal, in.zero));

    EXPECT_FP_EQ_ROUNDING_NEAREST(
        out.neg_zero, exact(-in.min_normal, in.min_normal, in.zero));
    EXPECT_FP_EQ_ROUNDING_UPWARD(out.neg_zero,
                                 exact(-in.min_normal, in.min_normal, in.zero));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(
        out.neg_zero, exact(-in.min_normal, in.min_normal, in.zero));
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(
        -out.min_denormal, exact(-in.min_normal, in.min_normal, in.zero));

    EXPECT_FP_EQ_ROUNDING_NEAREST(
        out.zero, exact(in.min_normal, in.min_normal, in.neg_zero));
    EXPECT_FP_EQ_ROUNDING_UPWARD(
        out.min_denormal, exact(in.min_normal, in.min_normal, in.neg_zero));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(
        out.zero, exact(in.min_normal, in.min_normal, in.neg_zero));
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(
        out.zero, exact(in.min_normal, in.min_normal, in.neg_zero));

    EXPECT_FP_EQ_ROUNDING_NEAREST(
        out.zero, exact(-in.min_normal, -in.min_normal, in.neg_zero));
    EXPECT_FP_EQ_ROUNDING_UPWARD(
        out.min_denormal, exact(-in.min_normal, -in.min_normal, in.neg_zero));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(
        out.zero, exact(-in.min_normal, -in.min_normal, in.neg_zero));
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(
        out.zero, exact(-in.min_normal, -in.min_normal, in.neg_zero));

    EXPECT_FP_EQ_ROUNDING_NEAREST(
        out.neg_zero, exact(in.min_normal, -in.min_normal, in.neg_zero));
    EXPECT_FP_EQ_ROUNDING_UPWARD(
        out.neg_zero, exact(in.min_normal, -in.min_normal, in.neg_zero));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(
        out.neg_zero, exact(in.min_normal, -in.min_normal, in.neg_zero));
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(
        -out.min_denormal, exact(in.min_normal, -in.min_normal, in.neg_zero));

    EXPECT_FP_EQ_ROUNDING_NEAREST(out.zero,
                                  exact(in.min_normal, in.min_normal, in.zero));
    EXPECT_FP_EQ_ROUNDING_UPWARD(out.min_denormal,
                                 exact(in.min_normal, in.min_normal, in.zero));
    EXPECT_FP_EQ_ROUNDING_TOWARD_ZERO(
        out.zero, exact(in.min_normal, in.min_normal, in.zero));
    EXPECT_FP_EQ_ROUNDING_DOWNWARD(
        out.zero, exact(in.min_normal, in.min_normal, in.zero));

    // Narrowing FMA with z = 0.0 must round the exact product only once.
    // float <- double: x * y = 2^-150 * (1 + 2^-78), just above half of
    // float's smallest subnormal. Rounding it to double first gives exactly
    // 2^-150, a tie that rounds to 0 instead of 2^-149. The float16 <- double
    // case uses the same mantissas, with x * y = 2^-25 * (1 + 2^-78).
    if constexpr (OutFPBits::FRACTION_LEN == 23 &&
                  InFPBits::FRACTION_LEN == 52) {
      EXPECT_FP_EQ_ROUNDING_NEAREST(
          OutType(0x1p-149), exact(InType(0x1.0000004p-75),
                                   InType(0x1.ffffff8000002p-76), in.zero));
    }
    if constexpr (OutFPBits::FRACTION_LEN == 10 &&
                  InFPBits::FRACTION_LEN == 52) {
      EXPECT_FP_EQ_ROUNDING_NEAREST(
          OutType(0x1p-24), exact(InType(0x1.0000004p-12),
                                  InType(0x1.ffffff8000002p-14), in.zero));
    }
  }
};

#define LIST_FMA_TESTS(Name, T, func)                                          \
  using LlvmLibc##Name##Test = FmaTestTemplate<T>;                             \
  TEST_F(LlvmLibc##Name##Test, SpecialNumbers) { test_special_numbers(&func); }

#define LIST_NARROWING_FMA_TESTS(Name, OutType, InType, func)                  \
  using LlvmLibc##Name##Test = FmaTestTemplate<OutType, InType>;               \
  TEST_F(LlvmLibc##Name##Test, SpecialNumbers) { test_special_numbers(&func); }

#endif // LLVM_LIBC_TEST_SRC_MATH_FMATEST_H
