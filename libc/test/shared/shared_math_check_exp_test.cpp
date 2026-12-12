//===-- Unittests for shared math check exception functions ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "shared/math_check_exceptions.h"
#include "src/__support/CPP/array.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/__support/FPUtil/float128.h"
#include "src/__support/FPUtil/float80.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/math/check/exp_exceptions.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::fputil::Float128;
using LIBC_NAMESPACE::fputil::Float80;

template <typename T>
class CheckExpTest : public LIBC_NAMESPACE::testing::Test {

  DECLARE_SPECIAL_CONSTANTS(T)

public:
  void run_test() {
    using LIBC_NAMESPACE::shared::check::exp_exceptions;
    using IntArray = LIBC_NAMESPACE::cpp::array<int, 4>;
    using Bounds = LIBC_NAMESPACE::math::check::exp_internal::Bounds<T>;

    const T upper = FPBits(Bounds::UPPER_BITS).get_val();
    const T lower = FPBits(Bounds::LOWER_BITS).get_val();
    // The neighbors of UPPER and LOWER towards 0: the largest value that does
    // not overflow and the smallest value that does not underflow.
    const T below_upper =
        FPBits(StorageType(Bounds::UPPER_BITS - StorageType(1))).get_val();
    const T above_lower =
        FPBits(StorageType(Bounds::LOWER_BITS - StorageType(1))).get_val();

    constexpr IntArray ROUNDING_MODES = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD,
                                         FE_TOWARDZERO};
    for (auto rm : ROUNDING_MODES) {
      EXPECT_EQ(FE_INVALID, exp_exceptions(sNaN, rm));
      EXPECT_EQ(FE_INVALID, exp_exceptions(neg_sNaN, rm));
      EXPECT_EQ(0, exp_exceptions(aNaN, rm));
      EXPECT_EQ(0, exp_exceptions(neg_aNaN, rm));
      EXPECT_EQ(0, exp_exceptions(inf, rm));
      EXPECT_EQ(0, exp_exceptions(neg_inf, rm));
      EXPECT_EQ(0, exp_exceptions(zero, rm));
      EXPECT_EQ(0, exp_exceptions(neg_zero, rm));
      EXPECT_EQ(FE_UNDERFLOW,
                exp_exceptions(neg_max_normal, rm) & FE_UNDERFLOW);
      EXPECT_EQ(FE_UNDERFLOW, exp_exceptions(lower, rm) & FE_UNDERFLOW);
      EXPECT_EQ(0, exp_exceptions(T(1), rm) & (~FE_INEXACT));

      EXPECT_EQ(FE_UNDERFLOW | FE_INEXACT, exp_exceptions(lower, rm));
      EXPECT_EQ(FE_INEXACT, exp_exceptions(above_lower, rm));
      EXPECT_EQ(FE_INEXACT, exp_exceptions(below_upper, rm));
      EXPECT_EQ(FE_INEXACT, exp_exceptions(min_denormal, rm));
      EXPECT_EQ(FE_INEXACT, exp_exceptions(neg_min_denormal, rm));
    }

    EXPECT_EQ(FE_OVERFLOW,
              exp_exceptions(max_normal, FE_TONEAREST) & FE_OVERFLOW);
    EXPECT_EQ(FE_OVERFLOW, exp_exceptions(max_normal, FE_UPWARD) & FE_OVERFLOW);
    EXPECT_EQ(0, exp_exceptions(max_normal, FE_DOWNWARD) & FE_OVERFLOW);
    EXPECT_EQ(0, exp_exceptions(max_normal, FE_TOWARDZERO) & FE_OVERFLOW);

    EXPECT_EQ(FE_OVERFLOW, exp_exceptions(upper, FE_TONEAREST) & FE_OVERFLOW);
    EXPECT_EQ(FE_OVERFLOW, exp_exceptions(upper, FE_UPWARD) & FE_OVERFLOW);
    EXPECT_EQ(0, exp_exceptions(upper, FE_DOWNWARD) & FE_OVERFLOW);
    EXPECT_EQ(0, exp_exceptions(upper, FE_TOWARDZERO) & FE_OVERFLOW);

    EXPECT_EQ(FE_OVERFLOW | FE_INEXACT, exp_exceptions(upper, FE_TONEAREST));
    EXPECT_EQ(FE_OVERFLOW | FE_INEXACT, exp_exceptions(upper, FE_UPWARD));
    EXPECT_EQ(FE_INEXACT, exp_exceptions(upper, FE_DOWNWARD));
    EXPECT_EQ(FE_INEXACT, exp_exceptions(upper, FE_TOWARDZERO));
  }
};

using LlvmLibcCheckExpTestFloat = CheckExpTest<float>;
using LlvmLibcCheckExpTestDouble = CheckExpTest<double>;
using LlvmLibcCheckExpTestLongDouble = CheckExpTest<long double>;
using LlvmLibcCheckExpTestBFloat16 = CheckExpTest<bfloat16>;
using LlvmLibcCheckExpTestFloat80 = CheckExpTest<Float80>;
using LlvmLibcCheckExpTestEmuFloat128 = CheckExpTest<Float128>;

TEST_F(LlvmLibcCheckExpTestFloat, CheckExpfExceptions) { run_test(); }
TEST_F(LlvmLibcCheckExpTestDouble, CheckExpExceptions) { run_test(); }
TEST_F(LlvmLibcCheckExpTestLongDouble, CheckExplExceptions) { run_test(); }
TEST_F(LlvmLibcCheckExpTestBFloat16, CheckExpbf16Exceptions) { run_test(); }
TEST_F(LlvmLibcCheckExpTestFloat80, CheckExpf80Exceptions) { run_test(); }
TEST_F(LlvmLibcCheckExpTestEmuFloat128, CheckExpf128Exceptions) { run_test(); }

#ifdef LIBC_TYPES_HAS_FLOAT16
using LlvmLibcCheckExpTestFloat16 = CheckExpTest<float16>;
TEST_F(LlvmLibcCheckExpTestFloat16, CheckExpf16Exceptions) { run_test(); }
#endif // LIBC_TYPES_HAS_FLOAT16

#ifdef LIBC_TYPES_FLOAT128_IS_NOT_LONG_DOUBLE
using LlvmLibcCheckExpTestFloat128 = CheckExpTest<float128>;
TEST_F(LlvmLibcCheckExpTestFloat128, CheckExpf128Exceptions) { run_test(); }
#endif // LIBC_TYPES_FLOAT128_IS_NOT_LONG_DOUBLE

// Non-canonical x86 80-bit encodings are invalid operands.
TEST(LlvmLibcCheckExpTestFloat80Encodings, InvalidEncodings) {
  using LIBC_NAMESPACE::shared::check::exp_exceptions;
  using FPBits = LIBC_NAMESPACE::fputil::FPBits<Float80>;
  using StorageType = FPBits::StorageType;
  using LIBC_NAMESPACE::math::check::exp_internal::make_bits;

  // Unnormal: non-zero exponent with the explicit bit cleared.
  const Float80 unnormal =
      FPBits(make_bits<StorageType>(0x3fff, 0x4000'0000'0000'0000)).get_val();
  // Pseudo-infinity: maximum exponent with the explicit bit cleared.
  const Float80 pseudo_inf =
      FPBits(make_bits<StorageType>(0x7fff, 0)).get_val();
  EXPECT_EQ(FE_INVALID, exp_exceptions(unnormal, FE_TONEAREST));
  EXPECT_EQ(FE_INVALID, exp_exceptions(pseudo_inf, FE_TONEAREST));
}
