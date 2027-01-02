//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for exceptional, small-rounding, narrowing, and hypot utilities.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fenv_macros.h"
#include "hdr/math_macros.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/bfloat16.h"
#include "src/__support/FPUtil/cast.h"
#include "src/__support/FPUtil/except_value_utils.h"
#include "src/__support/FPUtil/float128.h"
#include "src/__support/FPUtil/float80.h"
#include "src/__support/FPUtil/hypot.h"
#include "src/__support/libc_errno.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/sign.h"
#include "src/__support/uint128.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/FPMatcher.h"
#include "test/UnitTest/RoundingModeUtils.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::Sign;
using LIBC_NAMESPACE::fputil::BFloat16;
using LIBC_NAMESPACE::fputil::Float128;
using LIBC_NAMESPACE::fputil::Float80;
using LIBC_NAMESPACE::fputil::FPBits;
using LIBC_NAMESPACE::fputil::FPType;
using LIBC_NAMESPACE::fputil::get_fp_type;
using LIBC_NAMESPACE::fputil::raise_inexact_except_if_required;
using LIBC_NAMESPACE::fputil::raise_overflow_except_if_required;
using LIBC_NAMESPACE::fputil::raise_underflow_except_if_required;
using LIBC_NAMESPACE::fputil::round_from_bits;
using LIBC_NAMESPACE::fputil::round_result_slightly_away_from_zero;
using LIBC_NAMESPACE::fputil::round_result_slightly_down;
using LIBC_NAMESPACE::fputil::round_result_slightly_toward_zero;
using LIBC_NAMESPACE::fputil::round_result_slightly_up;
using LIBC_NAMESPACE::fputil::rounding_increment;
using LIBC_NAMESPACE::fputil::rounding_increments;
using LIBC_NAMESPACE::fputil::RoundingIncrements;
using LIBC_NAMESPACE::fputil::set_overflow;
using LIBC_NAMESPACE::fputil::set_underflow;
using LIBC_NAMESPACE::fputil::testing::ForceRoundingMode;
using LIBC_NAMESPACE::fputil::testing::RoundingMode;

#ifndef LIBC_MATH_HAS_NO_EXCEPT
// Standard IEEE 754 exceptions (excludes non-standard x86 FE_DENORM, which
// fullbuild FE_ALL_EXCEPT includes).
constexpr int IEEE_EXCEPT =
    FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW | FE_INEXACT;
#endif // !LIBC_MATH_HAS_NO_EXCEPT

template <typename T>
class LlvmLibcExceptValueUtilsTest
    : public LIBC_NAMESPACE::testing::FEnvSafeTest {
  DECLARE_SPECIAL_CONSTANTS(T)

  template <typename Func>
  void check_call(RoundingMode mode, T expected, int expected_except,
                  Func &&func) {
    ForceRoundingMode r(mode);
    if (!r.success)
      return;

    libc_errno = 0;
    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    T actual = func();
    EXPECT_FP_EQ(expected, actual);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT),
                expected_except);
    }
#else
    (void)expected_except;
#endif // LIBC_MATH_HAS_NO_EXCEPT
    EXPECT_MATH_ERRNO(ERANGE);
  }

  void check_all_roundings(T rn, T ru, T rd, T rz, int expected_except,
                           T (*fn_const)(), Sign runtime_sign,
                           bool is_overflow) {
    auto call_runtime = [&]() -> T {
      volatile bool neg = runtime_sign.is_neg();
      Sign s = neg ? Sign::NEG : Sign::POS;
      return is_overflow ? set_overflow<T>(s) : set_underflow<T>(s);
    };

    check_call(RoundingMode::Nearest, rn, expected_except, fn_const);
    check_call(RoundingMode::Nearest, rn, expected_except, call_runtime);
#ifndef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    check_call(RoundingMode::Upward, ru, expected_except, fn_const);
    check_call(RoundingMode::Upward, ru, expected_except, call_runtime);
    check_call(RoundingMode::Downward, rd, expected_except, fn_const);
    check_call(RoundingMode::Downward, rd, expected_except, call_runtime);
    check_call(RoundingMode::TowardZero, rz, expected_except, fn_const);
    check_call(RoundingMode::TowardZero, rz, expected_except, call_runtime);
#else
    (void)ru;
    (void)rd;
    (void)rz;
#endif
  }

public:
  void test_overflow() {
    constexpr int OVERFLOW_EXCEPTS = FE_OVERFLOW | FE_INEXACT;
    check_all_roundings(
        inf, inf, max_normal, max_normal, OVERFLOW_EXCEPTS,
        +[]() -> T { return set_overflow<T>(); }, Sign::POS,
        /*is_overflow=*/true);
    check_all_roundings(
        inf, inf, max_normal, max_normal, OVERFLOW_EXCEPTS,
        +[]() -> T { return set_overflow<T>(Sign::POS); }, Sign::POS,
        /*is_overflow=*/true);
    check_all_roundings(
        neg_inf, neg_max_normal, neg_inf, neg_max_normal, OVERFLOW_EXCEPTS,
        +[]() -> T { return set_overflow<T>(Sign::NEG); }, Sign::NEG,
        /*is_overflow=*/true);
  }

  void test_underflow() {
    constexpr int UNDERFLOW_EXCEPTS = FE_UNDERFLOW | FE_INEXACT;
    check_all_roundings(
        zero, min_denormal, zero, zero, UNDERFLOW_EXCEPTS,
        +[]() -> T { return set_underflow<T>(); }, Sign::POS,
        /*is_overflow=*/false);
    check_all_roundings(
        zero, min_denormal, zero, zero, UNDERFLOW_EXCEPTS,
        +[]() -> T { return set_underflow<T>(Sign::POS); }, Sign::POS,
        /*is_overflow=*/false);
    check_all_roundings(
        neg_zero, neg_zero, neg_min_denormal, neg_zero, UNDERFLOW_EXCEPTS,
        +[]() -> T { return set_underflow<T>(Sign::NEG); }, Sign::NEG,
        /*is_overflow=*/false);
  }

  void test_raise_except() {
    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    raise_overflow_except_if_required<T>();
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT),
                FE_OVERFLOW | FE_INEXACT);
    } else {
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), 0);
    }
#endif

    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    raise_underflow_except_if_required<T>();
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT),
                FE_UNDERFLOW | FE_INEXACT);
    } else {
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), 0);
    }
#endif

    constexpr RoundingMode MODES[] = {
        RoundingMode::Nearest, RoundingMode::Upward, RoundingMode::Downward,
        RoundingMode::TowardZero};
    for (RoundingMode mode : MODES) {
      ForceRoundingMode r(mode);
      if (!r.success)
        continue;
      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      raise_inexact_except_if_required<T>();
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      if (math_errhandling & MATH_ERREXCEPT) {
        EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT),
                  FE_INEXACT);
      } else {
        EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(FE_ALL_EXCEPT), 0);
      }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    }
  }
};

using ExceptValueTypes =
    LIBC_NAMESPACE::testing::Types<float, double, long double,
#ifdef LIBC_TYPES_HAS_FLOAT16
                                   float16,
#endif // LIBC_TYPES_HAS_FLOAT16
#ifdef LIBC_TYPES_HAS_NATIVE_FLOAT128
                                   float128,
#endif // LIBC_TYPES_HAS_NATIVE_FLOAT128
                                   BFloat16>;

TYPED_TEST_SUITE(LlvmLibcExceptValueUtilsTest, ExceptValueTypes);

TYPED_TEST(LlvmLibcExceptValueUtilsTest, SetOverflow) { this->test_overflow(); }

TYPED_TEST(LlvmLibcExceptValueUtilsTest, SetUnderflow) {
  this->test_underflow();
}

TYPED_TEST(LlvmLibcExceptValueUtilsTest, RaiseExceptIfRequired) {
  this->test_raise_except();
}

#if LIBC_HAS_CONSTANT_EVALUATION
template <typename T> constexpr bool constexpr_raise_except_check() {
  raise_overflow_except_if_required<T>();
  raise_underflow_except_if_required<T>();
  raise_inexact_except_if_required<T>();
  return true;
}

TEST(LlvmLibcExceptValueUtilsConstexprTest, ConstexprEval) {
  static_assert(constexpr_raise_except_check<float>());
  static_assert(constexpr_raise_except_check<double>());
  static_assert(constexpr_raise_except_check<long double>());

  static_assert(FPBits<float>(set_overflow<float>()).uintval() ==
                FPBits<float>::inf(Sign::POS).uintval());
  static_assert(FPBits<float>(set_overflow<float>(Sign::NEG)).uintval() ==
                FPBits<float>::inf(Sign::NEG).uintval());
  static_assert(FPBits<float>(set_underflow<float>()).uintval() ==
                FPBits<float>::zero(Sign::POS).uintval());
  static_assert(FPBits<float>(set_underflow<float>(Sign::NEG)).uintval() ==
                FPBits<float>::zero(Sign::NEG).uintval());

  static_assert(FPBits<double>(set_overflow<double>()).uintval() ==
                FPBits<double>::inf(Sign::POS).uintval());
  static_assert(FPBits<double>(set_overflow<double>(Sign::NEG)).uintval() ==
                FPBits<double>::inf(Sign::NEG).uintval());
  static_assert(FPBits<double>(set_underflow<double>()).uintval() ==
                FPBits<double>::zero(Sign::POS).uintval());
  static_assert(FPBits<double>(set_underflow<double>(Sign::NEG)).uintval() ==
                FPBits<double>::zero(Sign::NEG).uintval());

  static_assert(FPBits<float>(round_result_slightly_down(1.0f)).uintval() ==
                FPBits<float>(1.0f).uintval());
  static_assert(FPBits<float>(round_result_slightly_up(-1.0f)).uintval() ==
                FPBits<float>(-1.0f).uintval());
  static_assert(
      FPBits<float>(round_result_slightly_toward_zero(1.0f)).uintval() ==
      FPBits<float>(1.0f).uintval());
  static_assert(
      FPBits<float>(round_result_slightly_away_from_zero(-1.0f)).uintval() ==
      FPBits<float>(-1.0f).uintval());

  static_assert(FPBits<double>(round_result_slightly_down(1.0)).uintval() ==
                FPBits<double>(1.0).uintval());
  static_assert(FPBits<double>(round_result_slightly_up(-1.0)).uintval() ==
                FPBits<double>(-1.0).uintval());
  static_assert(
      FPBits<double>(round_result_slightly_toward_zero(-1.0)).uintval() ==
      FPBits<double>(-1.0).uintval());
  static_assert(
      FPBits<double>(round_result_slightly_away_from_zero(1.0)).uintval() ==
      FPBits<double>(1.0).uintval());
}
#endif // LIBC_HAS_CONSTANT_EVALUATION

template <typename T>
class LlvmLibcRoundResultSlightlyTest
    : public LIBC_NAMESPACE::testing::FEnvSafeTest {
  using Bits = FPBits<T>;
  using StorageType = typename Bits::StorageType;

  LIBC_NOINLINE static T eval_down(T x) {
    volatile T vx = x;
    volatile T out = round_result_slightly_down(vx);
    return out;
  }

  LIBC_NOINLINE static T eval_up(T x) {
    volatile T vx = x;
    volatile T out = round_result_slightly_up(vx);
    return out;
  }

  LIBC_NOINLINE static T eval_toward_zero(T x) {
    volatile T vx = x;
    volatile T out = round_result_slightly_toward_zero(vx);
    return out;
  }

  LIBC_NOINLINE static T eval_away_from_zero(T x) {
    volatile T vx = x;
    volatile T out = round_result_slightly_away_from_zero(vx);
    return out;
  }

  static T step_away(T x) {
    return Bits(static_cast<StorageType>(Bits(x).uintval() + StorageType(1)))
        .get_val();
  }

  static T step_toward_zero(T x) {
    Bits xb(x);
    StorageType u = xb.uintval();
    if (xb.get_mantissa() == 0) {
      StorageType dec_exp =
          static_cast<StorageType>(u - (StorageType(1) << Bits::SIG_LEN));
      return Bits(static_cast<StorageType>(dec_exp | Bits::SIG_MASK)).get_val();
    }
    return Bits(static_cast<StorageType>(u - StorageType(1))).get_val();
  }

  static T step_up(T x) {
    return Bits(x).is_neg() ? step_toward_zero(x) : step_away(x);
  }

  static T step_down(T x) {
    return Bits(x).is_neg() ? step_away(x) : step_toward_zero(x);
  }

  void verify_call(RoundingMode mode, T expected, T (*fn)(T), T input) {
    ForceRoundingMode r(mode);
    if (!r.success)
      return;
    LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
    T actual = fn(input);
    EXPECT_FP_EQ(expected, actual);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
    if (math_errhandling & MATH_ERREXCEPT) {
      EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), FE_INEXACT);
    }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
  }

public:
  void test_values() {
    // Test 1.0, non-power-of-two 1.5, and the precondition boundary
    // 2^(E_min + FRACTION_LEN + 2) for both signs.
    constexpr StorageType ONE_U = Bits::one(Sign::POS).uintval();
    constexpr StorageType ONE_HALF_U = static_cast<StorageType>(
        ONE_U | (StorageType(1) << (Bits::FRACTION_LEN - 1)));
    constexpr StorageType BOUND_U = static_cast<StorageType>(
        Bits::min_normal().uintval() +
        (StorageType(Bits::FRACTION_LEN + 2) << Bits::SIG_LEN));
    const T magnitudes[3] = {
        Bits(ONE_U).get_val(),
        Bits(ONE_HALF_U).get_val(),
        Bits(BOUND_U).get_val(),
    };

    const RoundingMode modes[4] = {
        RoundingMode::Nearest,
        RoundingMode::Upward,
        RoundingMode::Downward,
        RoundingMode::TowardZero,
    };

    for (int i = 0; i < 3; ++i) {
      for (int s = 0; s < 2; ++s) {
        T x = (s == 0)
                  ? magnitudes[i]
                  : Bits(static_cast<StorageType>(
                             Bits(magnitudes[i]).uintval() | Bits::SIGN_MASK))
                        .get_val();
        bool neg = (s == 1);

        for (int m = 0; m < 4; ++m) {
          RoundingMode mode = modes[m];
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
          if (mode != RoundingMode::Nearest)
            continue;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY

          // round_result_slightly_down(x) = x - eps:
          bool down_steps = (mode == RoundingMode::Downward) ||
                            (mode == RoundingMode::TowardZero && !neg);
          verify_call(mode, down_steps ? step_down(x) : x, &eval_down, x);

          // round_result_slightly_up(x) = x + eps:
          bool up_steps = (mode == RoundingMode::Upward) ||
                          (mode == RoundingMode::TowardZero && neg);
          verify_call(mode, up_steps ? step_up(x) : x, &eval_up, x);

          // round_result_slightly_toward_zero(x):
          T exp_tz = neg ? (up_steps ? step_up(x) : x)
                         : (down_steps ? step_down(x) : x);
          verify_call(mode, exp_tz, &eval_toward_zero, x);

          // round_result_slightly_away_from_zero(x):
          T exp_afz = neg ? (down_steps ? step_down(x) : x)
                          : (up_steps ? step_up(x) : x);
          verify_call(mode, exp_afz, &eval_away_from_zero, x);
        }
      }
    }
  }
};

using RoundSlightlyTypes =
    LIBC_NAMESPACE::testing::Types<float, double, long double
#ifdef LIBC_TYPES_HAS_FLOAT16
                                   ,
                                   float16
#endif // LIBC_TYPES_HAS_FLOAT16
#ifdef LIBC_TYPES_HAS_NATIVE_FLOAT128
                                   ,
                                   float128
#endif // LIBC_TYPES_HAS_NATIVE_FLOAT128
                                   >;

TYPED_TEST_SUITE(LlvmLibcRoundResultSlightlyTest, RoundSlightlyTypes);

TYPED_TEST(LlvmLibcRoundResultSlightlyTest, AllRoundingModes) {
  this->test_values();
}

template <typename T>
class LlvmLibcSmallUnderflowTest
    : public LIBC_NAMESPACE::testing::FEnvSafeTest {
  using Bits = FPBits<T>;
  using StorageType = typename Bits::StorageType;

  // Non-inlined volatile wrappers prevent compilers from folding or reordering
  // FP operations across ForceRoundingMode, clear_except, and test_except
  // without requiring -frounding-math.
  template <bool SetErrno, bool AfterRounding>
  LIBC_NOINLINE static T eval_up(T x) {
    volatile T vx = x;
    volatile T out =
        LIBC_NAMESPACE::fputil::round_small_up<SetErrno, AfterRounding>(vx);
    return out;
  }

  template <bool SetErrno, bool AfterRounding>
  LIBC_NOINLINE static T eval_down(T x) {
    volatile T vx = x;
    volatile T out =
        LIBC_NAMESPACE::fputil::round_small_down<SetErrno, AfterRounding>(vx);
    return out;
  }

  template <bool SetErrno, bool AfterRounding>
  LIBC_NOINLINE static T eval_away(T x) {
    volatile T vx = x;
    volatile T out =
        LIBC_NAMESPACE::fputil::round_small_away_from_zero<SetErrno,
                                                           AfterRounding>(vx);
    return out;
  }

  template <bool SetErrno, bool AfterRounding>
  LIBC_NOINLINE static T eval_toward(T x) {
    volatile T vx = x;
    volatile T out =
        LIBC_NAMESPACE::fputil::round_small_toward_zero<SetErrno,
                                                        AfterRounding>(vx);
    return out;
  }

  template <bool SetErrno, bool AfterRounding> void check_round_small_combo() {
    const T zero = Bits::zero(Sign::POS).get_val();
    const T neg_zero = Bits::zero(Sign::NEG).get_val();
    const T min_sub = Bits::min_subnormal(Sign::POS).get_val();
    const T neg_min_sub = Bits::min_subnormal(Sign::NEG).get_val();
    const T mid_sub = Bits(StorageType(3)).get_val();
    const T neg_mid_sub = Bits(Bits::SIGN_MASK | StorageType(3)).get_val();
    const T max_sub = Bits::max_subnormal(Sign::POS).get_val();
    const T neg_max_sub = Bits::max_subnormal(Sign::NEG).get_val();
    const T min_norm = Bits::min_normal(Sign::POS).get_val();
    const T neg_min_norm = Bits::min_normal(Sign::NEG).get_val();
    const T two_min_norm = Bits(Bits::min_normal().uintval() +
                                (StorageType(1) << Bits::FRACTION_LEN))
                               .get_val();

    const RoundingMode modes[4] = {
        RoundingMode::Nearest,
        RoundingMode::Upward,
        RoundingMode::Downward,
        RoundingMode::TowardZero,
    };

    for (int m = 0; m < 4; ++m) {
      RoundingMode mode = modes[m];
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      if (mode != RoundingMode::Nearest)
        continue;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      ForceRoundingMode r(mode);
      if (!r.success)
        continue;

      // Signed zeros must be exact with no exceptions or errno.
      const T zeros[2] = {zero, neg_zero};
      for (int i = 0; i < 2; ++i) {
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        T out_up = eval_up<SetErrno, AfterRounding>(zeros[i]);
        EXPECT_FP_EQ(zeros[i], out_up);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), 0);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        EXPECT_MATH_ERRNO(0);

        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        T out_tz = eval_toward<SetErrno, AfterRounding>(zeros[i]);
        EXPECT_FP_EQ(zeros[i], out_tz);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), 0);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        EXPECT_MATH_ERRNO(0);
      }

      // Helper to verify expected output, fenv flags, and errno.
      auto verify = [&](T expected, bool expect_underflow, T actual) {
        (void)expect_underflow;
        EXPECT_FP_EQ(expected, actual);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          int expected_exc =
              expect_underflow ? (FE_UNDERFLOW | FE_INEXACT) : FE_INEXACT;
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    expected_exc);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        EXPECT_MATH_ERRNO((SetErrno && expect_underflow) ? ERANGE : 0);
      };

      // 1) Normal input > min_normal: FE_INEXACT only, never FE_UNDERFLOW.
      {
        T exp_away = (mode == RoundingMode::Upward)
                         ? Bits(Bits(two_min_norm).uintval() + 1).get_val()
                         : two_min_norm;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(exp_away, /*expect_underflow=*/false,
               eval_away<SetErrno, AfterRounding>(two_min_norm));

        T exp_tz =
            (mode == RoundingMode::Downward || mode == RoundingMode::TowardZero)
                ? Bits(Bits(two_min_norm).uintval() - 1).get_val()
                : two_min_norm;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(exp_tz, /*expect_underflow=*/false,
               eval_toward<SetErrno, AfterRounding>(two_min_norm));
      }

      // 2) Subnormal inputs (min_sub, neg_min_sub, mid_sub, neg_mid_sub,
      //    max_sub, neg_max_sub): always underflow in both modes, even when
      //    max_sub rounds up to min_norm.
      {
        T exp_tz =
            (mode == RoundingMode::Downward || mode == RoundingMode::TowardZero)
                ? zero
                : min_sub;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(exp_tz, /*expect_underflow=*/true,
               eval_toward<SetErrno, AfterRounding>(min_sub));

        T nexp_tz =
            (mode == RoundingMode::Upward || mode == RoundingMode::TowardZero)
                ? neg_zero
                : neg_min_sub;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(nexp_tz, /*expect_underflow=*/true,
               eval_toward<SetErrno, AfterRounding>(neg_min_sub));

        T mexp_up = (mode == RoundingMode::Upward)
                        ? Bits(StorageType(4)).get_val()
                        : mid_sub;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(mexp_up, /*expect_underflow=*/true,
               eval_up<SetErrno, AfterRounding>(mid_sub));

        T nmexp_down = (mode == RoundingMode::Downward)
                           ? Bits(Bits::SIGN_MASK | StorageType(4)).get_val()
                           : neg_mid_sub;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(nmexp_down, /*expect_underflow=*/true,
               eval_down<SetErrno, AfterRounding>(neg_mid_sub));

        T sexp_away = (mode == RoundingMode::Upward) ? min_norm : max_sub;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(sexp_away, /*expect_underflow=*/true,
               eval_away<SetErrno, AfterRounding>(max_sub));

        T nsexp_away =
            (mode == RoundingMode::Downward) ? neg_min_norm : neg_max_sub;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(nsexp_away, /*expect_underflow=*/true,
               eval_away<SetErrno, AfterRounding>(neg_max_sub));
      }

      // 3) Critical boundary: +/-min_normal.
      // - Stepping away from zero: |v| > 2^E_min, never underflows in either
      //   mode.
      // - Stepping toward zero: |v| < 2^E_min.
      //   * Before rounding (AfterRounding = false): always underflows.
      //   * After rounding (AfterRounding = true): underflows only when rounded
      //     toward zero to +/-max_subnormal.
      {
        T exp_away = (mode == RoundingMode::Upward)
                         ? Bits(Bits::min_normal().uintval() + 1).get_val()
                         : min_norm;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(exp_away, /*expect_underflow=*/false,
               eval_up<SetErrno, AfterRounding>(min_norm));

        bool rounds_to_sub = (mode == RoundingMode::Downward ||
                              mode == RoundingMode::TowardZero);
        T exp_down = rounds_to_sub ? max_sub : min_norm;
        bool expect_uf_pos = !AfterRounding || rounds_to_sub;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(exp_down, expect_uf_pos,
               eval_down<SetErrno, AfterRounding>(min_norm));

        bool neg_rounds_to_sub =
            (mode == RoundingMode::Upward || mode == RoundingMode::TowardZero);
        T nexp_up = neg_rounds_to_sub ? neg_max_sub : neg_min_norm;
        bool expect_uf_neg = !AfterRounding || neg_rounds_to_sub;
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        verify(nexp_up, expect_uf_neg,
               eval_up<SetErrno, AfterRounding>(neg_min_norm));
      }
    }
  }

public:
  void test_all_combos() {
    check_round_small_combo</*SetErrno=*/true, /*AfterRounding=*/true>();
    check_round_small_combo</*SetErrno=*/false, /*AfterRounding=*/true>();
    check_round_small_combo</*SetErrno=*/true, /*AfterRounding=*/false>();
    check_round_small_combo</*SetErrno=*/false, /*AfterRounding=*/false>();
  }
};

using SmallUnderflowTypes = LIBC_NAMESPACE::testing::Types<float, double>;
TYPED_TEST_SUITE(LlvmLibcSmallUnderflowTest, SmallUnderflowTypes);

TYPED_TEST(LlvmLibcSmallUnderflowTest, RoundSmallAllBoundaryModes) {
  this->test_all_combos();
}

class LlvmLibcNarrowingAndHypotBoundaryTest
    : public LIBC_NAMESPACE::testing::FEnvSafeTest {
  template <bool AfterRounding> LIBC_NOINLINE static float eval_cast(double v) {
    volatile double vv = v;
    volatile float out =
        LIBC_NAMESPACE::fputil::cast<float, double, AfterRounding>(vv);
    return out;
  }

  template <bool AfterRounding> void check_cast_double_to_float() {
    const RoundingMode modes[4] = {
        RoundingMode::Nearest,
        RoundingMode::Upward,
        RoundingMode::Downward,
        RoundingMode::TowardZero,
    };

    for (int s = 0; s < 2; ++s) {
      double sign = (s == 0) ? 1.0 : -1.0;
      float min_norm_f = (s == 0) ? 0x1.0p-126f : -0x1.0p-126f;
      float max_sub_f = (s == 0) ? 0x1.fffffcp-127f : -0x1.fffffcp-127f;

      for (int m = 0; m < 4; ++m) {
        RoundingMode mode = modes[m];
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        if (mode != RoundingMode::Nearest)
          continue;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        ForceRoundingMode r(mode);
        if (!r.success)
          continue;

        bool away_from_zero = (s == 0 && mode == RoundingMode::Upward) ||
                              (s == 1 && mode == RoundingMode::Downward);

        // Case A: exact max_subnormal (0x1.fffffcp-127) -> exact, 0 exceptions.
        {
          LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
          float out = eval_cast<AfterRounding>(sign * 0x1.fffffcp-127);
          EXPECT_FP_EQ(max_sub_f, out);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
          if (math_errhandling & MATH_ERREXCEPT) {
            EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), 0);
          }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        }

        // Case B: 0x1.fffffe8p-127 (2^-126 - 0.75 * 2^-150):
        // - Subnormal 23-bit rounding: rounds to min_normal in Nearest & away.
        // - Unbounded 24-bit rounding (ulp = 2^-150): rounds to 0x1.fffffep-127
        //   (< min_normal) in Nearest, and reaches min_normal only in
        //   away_from_zero.
        {
          LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
          float out = eval_cast<AfterRounding>(sign * 0x1.fffffe8p-127);
          float expected = (mode == RoundingMode::Nearest || away_from_zero)
                               ? min_norm_f
                               : max_sub_f;
          EXPECT_FP_EQ(expected, out);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
          if (math_errhandling & MATH_ERREXCEPT) {
            bool uf = !AfterRounding || !away_from_zero;
            int expected_exc = uf ? (FE_UNDERFLOW | FE_INEXACT) : FE_INEXACT;
            EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                      expected_exc);
          }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        }

        // Case C: 0x1.ffffffp-127 (2^-126 - 2^-151):
        // - Unbounded 24-bit rounding reaches min_normal in Nearest and
        //   away_from_zero.
        {
          LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
          float out = eval_cast<AfterRounding>(sign * 0x1.ffffffp-127);
          bool reaches_min_norm =
              (mode == RoundingMode::Nearest || away_from_zero);
          float expected = reaches_min_norm ? min_norm_f : max_sub_f;
          EXPECT_FP_EQ(expected, out);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
          if (math_errhandling & MATH_ERREXCEPT) {
            bool uf = !AfterRounding || !reaches_min_norm;
            int expected_exc = uf ? (FE_UNDERFLOW | FE_INEXACT) : FE_INEXACT;
            EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                      expected_exc);
          }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        }
      }
    }
  }

  template <typename T, bool AfterRounding>
  LIBC_NOINLINE static T eval_hypot(T x, T y) {
    volatile T vx = x;
    volatile T vy = y;
    volatile T out = LIBC_NAMESPACE::fputil::hypot<T, AfterRounding>(vx, vy);
    return out;
  }

  template <typename T, typename BType>
  void check_hypot_boundary_type(BType b_even_mant, BType b_odd_lo_mant,
                                 BType b_odd_hi_mant) {
    using Bits = FPBits<T>;
    const T max_sub = Bits::max_subnormal().get_val();
    const T min_norm = Bits::min_normal().get_val();
    const T b_even = Bits(b_even_mant).get_val();
    const T b_odd_lo = Bits(b_odd_lo_mant).get_val();
    const T b_odd_hi = Bits(b_odd_hi_mant).get_val();

    const RoundingMode modes[4] = {
        RoundingMode::Nearest,
        RoundingMode::Upward,
        RoundingMode::Downward,
        RoundingMode::TowardZero,
    };

    for (int m = 0; m < 4; ++m) {
      RoundingMode mode = modes[m];
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      if (mode != RoundingMode::Nearest)
        continue;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      ForceRoundingMode r(mode);
      if (!r.success)
        continue;

      auto run_both = [&](T x, T y, T expected, [[maybe_unused]] bool uf_before,
                          [[maybe_unused]] bool uf_after) {
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        T out_before = eval_hypot<T, /*AfterRounding=*/false>(x, y);
        EXPECT_FP_EQ(expected, out_before);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          int exc = uf_before ? (FE_UNDERFLOW | FE_INEXACT) : FE_INEXACT;
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), exc);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT

        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        T out_after = eval_hypot<T, /*AfterRounding=*/true>(x, y);
        EXPECT_FP_EQ(expected, out_after);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          int exc = uf_after ? (FE_UNDERFLOW | FE_INEXACT) : FE_INEXACT;
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT), exc);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
      };

      // 1) hypot(max_sub, max_sub) ~ sqrt(2) * min_norm > min_norm:
      //    never underflows in either mode.
      {
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        T res_b = eval_hypot<T, /*AfterRounding=*/false>(max_sub, max_sub);
        EXPECT_TRUE(Bits(res_b).is_normal());
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    FE_INEXACT);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        T res_a = eval_hypot<T, /*AfterRounding=*/true>(max_sub, max_sub);
        EXPECT_FP_EQ(res_b, res_a);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    FE_INEXACT);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
      }

      // 2) y_full == ONE - 2 (round_bit == 0, r > 0):
      //    FE_UPWARD carries IEEE subnormal to min_norm, but p-bit unbounded
      //    rounds to ONE - 1 < ONE, so both modes raise FE_UNDERFLOW.
      run_both(max_sub, b_even,
               (mode == RoundingMode::Upward) ? min_norm : max_sub,
               /*uf_before=*/true, /*uf_after=*/true);

      // 3) y_full == ONE - 1, 0 < r < ONE:
      //    Nearest and Upward round IEEE result to min_norm; p-bit unbounded
      //    reaches min_norm only in Upward.
      run_both(max_sub, b_odd_lo,
               (mode == RoundingMode::Nearest || mode == RoundingMode::Upward)
                   ? min_norm
                   : max_sub,
               /*uf_before=*/true,
               /*uf_after=*/(mode != RoundingMode::Upward));

      // 4) y_full == ONE - 1, r >= ONE:
      //    p-bit unbounded reaches min_norm in both Nearest and Upward.
      run_both(max_sub, b_odd_hi,
               (mode == RoundingMode::Nearest || mode == RoundingMode::Upward)
                   ? min_norm
                   : max_sub,
               /*uf_before=*/true,
               /*uf_after=*/
               (mode != RoundingMode::Nearest && mode != RoundingMode::Upward));
    }
  }

public:
  void run_cast_tests() {
    check_cast_double_to_float</*AfterRounding=*/true>();
    check_cast_double_to_float</*AfterRounding=*/false>();
  }

  void run_hypot_tests() {
    check_hypot_boundary_type<float, uint32_t>(2000U, 3000U, 4000U);
    check_hypot_boundary_type<double, uint64_t>(50'000'000ULL, 70'000'000ULL,
                                                90'000'000ULL);
  }
};

TEST_F(LlvmLibcNarrowingAndHypotBoundaryTest, CastDoubleToFloatAllModes) {
  run_cast_tests();
}

TEST_F(LlvmLibcNarrowingAndHypotBoundaryTest, HypotMinNormalBoundary) {
  run_hypot_tests();
}

#if LIBC_HAS_CONSTANT_EVALUATION
// Compile-time constexpr checks for rounding_increment, round_from_bits, and
// cross-precision set_overflow (round-to-nearest-even in constant evaluation).
static_assert(rounding_increment<void>(false, false, false, Sign::POS) == 0U);
static_assert(rounding_increment<void>(false, false, true, Sign::POS) == 0U);
static_assert(rounding_increment<void>(false, true, false, Sign::POS) == 0U);
static_assert(rounding_increment<void>(true, true, false, Sign::POS) == 1U);
static_assert(rounding_increment<void>(false, true, true, Sign::POS) == 1U);
static_assert(rounding_increment<void>(true, true, false, Sign::NEG) == 1U);
static_assert(rounding_increments<void>(Sign::POS).inc0 == 0U);
static_assert(rounding_increments<void>(Sign::POS).inc1 == 1U);
static_assert(
    rounding_increments<void, /*RaiseInexact=*/false>(Sign::NEG).inc0 == 0U);
static_assert(
    rounding_increments<void, /*RaiseInexact=*/false>(Sign::NEG).inc1 == 1U);

static_assert(round_from_bits<float>(127U, 0U, false, false) == 1.0f);
static_assert(round_from_bits<float>(127U, 0U, true, false) == 1.0f);
static_assert(round_from_bits<float>(127U, 1U, true, false) == 0x1.000004p+0f);
static_assert(round_from_bits<float>(0U, 0x7F'FFFFU, true, false) ==
              FPBits<float>::min_normal().get_val());
static_assert(round_from_bits<float>(127U, 0x7F'FFFFU, true, true) == 2.0f);
static_assert(round_from_bits<float>(254U, 0x7F'FFFFU, true, false,
                                     Sign::NEG) ==
              FPBits<float>::inf(Sign::NEG).get_val());

static_assert(round_from_bits<double>(1023U, 0ULL, false, false) == 1.0);
static_assert(round_from_bits<double>(1023U, 1ULL, true, false, Sign::NEG) ==
              -0x1.0000000000002p+0);
static_assert(round_from_bits<double>(0U, 0x000F'FFFF'FFFF'FFFFULL, true,
                                      false) ==
              FPBits<double>::min_normal().get_val());
static_assert(round_from_bits<double>(2046U, 0x000F'FFFF'FFFF'FFFFULL, true,
                                      false) ==
              FPBits<double>::inf().get_val());

static_assert(round_from_bits<Float80>(0U, 0x7FFF'FFFF'FFFF'FFFFULL, true,
                                       false) ==
              FPBits<Float80>::min_normal().get_val());
static_assert(
    round_from_bits<Float80>(0x3FFFU, 0xFFFF'FFFF'FFFF'FFFFULL, true, false) ==
    FPBits<Float80>((UInt128(0x4000U) << 64) | (1ULL << 63)).get_val());
static_assert(round_from_bits<Float80>(0x7FFEU, 0xFFFF'FFFF'FFFF'FFFFULL, true,
                                       false, Sign::NEG) ==
              FPBits<Float80>::inf(Sign::NEG).get_val());

static_assert(round_from_bits<Float128>(0U, (UInt128(1) << 112) - 1, true,
                                        false) ==
              FPBits<Float128>::min_normal().get_val());
static_assert(round_from_bits<Float128>(0x7FFEU, (UInt128(1) << 112) - 1, true,
                                        false) ==
              FPBits<Float128>::inf().get_val());

static_assert(set_overflow<double, float>(Sign::POS) ==
              FPBits<double>::inf(Sign::POS).get_val());
static_assert(set_overflow<Float80, double>(Sign::NEG) ==
              FPBits<Float80>::inf(Sign::NEG).get_val());
static_assert(set_overflow<Float128, double>(Sign::POS) ==
              FPBits<Float128>::inf(Sign::POS).get_val());
#endif // LIBC_HAS_CONSTANT_EVALUATION

template <typename T>
class LlvmLibcRoundFromBitsTest : public LIBC_NAMESPACE::testing::FEnvSafeTest {
  using Bits = FPBits<T>;
  using StorageType = typename Bits::StorageType;
  using MantType = LIBC_NAMESPACE::fputil::internal::RoundFromBitsMantType<T>;
  static constexpr bool IS_F80 = (get_fp_type<T>() == FPType::X86_Binary80);

  static uint32_t expected_inc(RoundingMode mode, Sign sign, bool lsb,
                               bool round_bit, bool sticky) {
    if (!(round_bit || sticky))
      return 0U;
    if (mode == RoundingMode::Nearest)
      return (round_bit && (lsb || sticky)) ? 1U : 0U;
    if (mode == RoundingMode::Upward)
      return sign.is_pos() ? 1U : 0U;
    if (mode == RoundingMode::Downward)
      return sign.is_neg() ? 1U : 0U;
    return 0U;
  }

  static T expected_overflow(RoundingMode mode, Sign sign) {
    bool to_inf = (mode == RoundingMode::Nearest) ||
                  (mode == RoundingMode::Upward && sign.is_pos()) ||
                  (mode == RoundingMode::Downward && sign.is_neg());
    return to_inf ? Bits::inf(sign).get_val()
                  : Bits::max_normal(sign).get_val();
  }

  static T pack_exact(uint32_t exp, MantType mant, Sign sign) {
    StorageType res_u;
    if constexpr (IS_F80) {
      res_u = (static_cast<StorageType>(exp) << 64) |
              static_cast<StorageType>(mant);
    } else {
      res_u = static_cast<StorageType>(
          (static_cast<StorageType>(exp) << Bits::SIG_LEN) | mant);
    }
    if (sign.is_neg())
      res_u = static_cast<StorageType>(res_u | Bits::SIGN_MASK);
    return Bits(res_u).get_val();
  }

  template <typename EvalT>
  LIBC_NOINLINE static T call_round_from_bits(uint32_t out_exp, MantType mant,
                                              bool round_bit, bool sticky,
                                              Sign sign) {
    return round_from_bits<T, EvalT>(out_exp, mant, round_bit, sticky, sign);
  }

  template <typename EvalT>
  LIBC_NOINLINE static T call_set_overflow(Sign sign) {
    return set_overflow<T, EvalT>(sign);
  }

  template <typename EvalT> void check_overflow_eval() {
    const RoundingMode modes[4] = {RoundingMode::Nearest, RoundingMode::Upward,
                                   RoundingMode::Downward,
                                   RoundingMode::TowardZero};
    const Sign signs[2] = {Sign::POS, Sign::NEG};

    for (RoundingMode mode : modes) {
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      if (mode != RoundingMode::Nearest)
        continue;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      ForceRoundingMode r(mode);
      if (!r.success)
        continue;

      for (Sign sign : signs) {
        libc_errno = 0;
        LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
        T actual = call_set_overflow<EvalT>(sign);
        EXPECT_FP_EQ(expected_overflow(mode, sign), actual);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
        if (math_errhandling & MATH_ERREXCEPT) {
          EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                    FE_OVERFLOW | FE_INEXACT);
        }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
        EXPECT_MATH_ERRNO(ERANGE);
      }
    }
  }

  template <typename EvalT> void check_round_from_bits_eval() {
    const RoundingMode modes[4] = {RoundingMode::Nearest, RoundingMode::Upward,
                                   RoundingMode::Downward,
                                   RoundingMode::TowardZero};
    const Sign signs[2] = {Sign::POS, Sign::NEG};

    constexpr uint32_t MAX_EXP = (1U << Bits::EXP_LEN) - 2U;
    constexpr uint32_t BIAS = static_cast<uint32_t>(Bits::EXP_BIAS);
    constexpr MantType MAX_SUB_MANT = []() constexpr -> MantType {
      if constexpr (IS_F80)
        return 0x7FFF'FFFF'FFFF'FFFFULL;
      else
        return static_cast<MantType>(Bits::FRACTION_MASK);
    }();
    constexpr MantType NORM_MIN_MANT = []() constexpr -> MantType {
      if constexpr (IS_F80)
        return 1ULL << 63;
      else
        return MantType(0);
    }();
    constexpr MantType NORM_MAX_MANT = []() constexpr -> MantType {
      if constexpr (IS_F80)
        return 0xFFFF'FFFF'FFFF'FFFFULL;
      else
        return static_cast<MantType>(Bits::FRACTION_MASK);
    }();
    // Full-mantissa interior patterns (even LSB and odd LSB).
    constexpr MantType INTERIOR_EVEN = []() constexpr -> MantType {
      if constexpr (IS_F80)
        return 0xA5A5'5A5A'F0F0'0F0EULL;
      else
        return static_cast<MantType>(Bits::FRACTION_MASK & ~StorageType(3));
    }();
    constexpr MantType INTERIOR_ODD =
        static_cast<MantType>(INTERIOR_EVEN | MantType(1));

    struct Case {
      uint32_t exp;
      MantType mant;
      bool carries_to_next_exp;
      bool overflows_on_inc;
    };
    const Case cases[] = {
        {0U, MantType(0), false, false},       // zero / small subnormal
        {0U, MAX_SUB_MANT, true, false},       // subnormal -> min_normal
        {BIAS, INTERIOR_EVEN, false, false},   // interior normal (even LSB)
        {BIAS, INTERIOR_ODD, false, false},    // interior normal (odd LSB)
        {BIAS, NORM_MAX_MANT, true, false},    // normal exponent carry
        {MAX_EXP, NORM_MAX_MANT, false, true}, // max_normal -> overflow
    };

    for (RoundingMode mode : modes) {
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      if (mode != RoundingMode::Nearest)
        continue;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
      ForceRoundingMode r(mode);
      if (!r.success)
        continue;

      for (Sign sign : signs) {
        for (const Case &c : cases) {
          bool lsb = (static_cast<uint64_t>(c.mant) & 1ULL) != 0;
          for (int rb = 0; rb <= 1; ++rb) {
            for (int st = 0; st <= 1; ++st) {
              bool round_bit = rb != 0;
              bool sticky = st != 0;
              uint32_t inc = expected_inc(mode, sign, lsb, round_bit, sticky);
              bool ovf = c.overflows_on_inc && (inc != 0U);

              T expected;
              if (ovf) {
                expected = expected_overflow(mode, sign);
              } else if (inc == 0U) {
                expected = pack_exact(c.exp, c.mant, sign);
              } else if (c.carries_to_next_exp) {
                expected = pack_exact(c.exp + 1U, NORM_MIN_MANT, sign);
              } else {
                expected = pack_exact(
                    c.exp,
                    static_cast<MantType>(c.mant + static_cast<MantType>(inc)),
                    sign);
              }

              libc_errno = 0;
              LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
              T actual = call_round_from_bits<EvalT>(c.exp, c.mant, round_bit,
                                                     sticky, sign);
              EXPECT_FP_EQ(expected, actual);

#ifndef LIBC_MATH_HAS_NO_EXCEPT
              if (math_errhandling & MATH_ERREXCEPT) {
                int exp_exc = ovf ? (FE_OVERFLOW | FE_INEXACT)
                                  : ((round_bit || sticky) ? FE_INEXACT : 0);
                EXPECT_EQ(LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT),
                          exp_exc);
              }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
              if (ovf) {
                EXPECT_MATH_ERRNO(ERANGE);
              } else {
                EXPECT_MATH_ERRNO(0);
              }
            }
          }
        }
      }
    }
  }

public:
  void test_all() {
    check_overflow_eval<T>();
    check_overflow_eval<void>();
    check_overflow_eval<float>();
    check_overflow_eval<double>();

    check_round_from_bits_eval<void>();
    check_round_from_bits_eval<float>();
    check_round_from_bits_eval<double>();
  }
};

using RoundFromBitsTypes =
    LIBC_NAMESPACE::testing::Types<BFloat16,
#ifdef LIBC_TYPES_HAS_FLOAT16
                                   float16,
#endif // LIBC_TYPES_HAS_FLOAT16
                                   float, double, long double, Float80,
                                   Float128>;

TYPED_TEST_SUITE(LlvmLibcRoundFromBitsTest, RoundFromBitsTypes);

TYPED_TEST(LlvmLibcRoundFromBitsTest, AllModesAndEvalTypes) {
  this->test_all();
}

template <typename EvalT, bool RaiseInexact>
LIBC_NOINLINE static RoundingIncrements call_rounding_increments(Sign sign) {
  return rounding_increments<EvalT, RaiseInexact>(sign);
}

template <typename EvalT, bool RaiseInexact>
static void check_rounding_increments_eval() {
  const RoundingMode modes[4] = {RoundingMode::Nearest, RoundingMode::Upward,
                                 RoundingMode::Downward,
                                 RoundingMode::TowardZero};
  const Sign signs[2] = {Sign::POS, Sign::NEG};

  for (RoundingMode mode : modes) {
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    if (mode != RoundingMode::Nearest)
      continue;
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
    ForceRoundingMode r(mode);
    if (!r.success)
      continue;

    for (Sign sign : signs) {
      uint32_t exp0 = (mode == RoundingMode::Upward && sign.is_pos()) ||
                              (mode == RoundingMode::Downward && sign.is_neg())
                          ? 1U
                          : 0U;
      uint32_t exp1 = (mode == RoundingMode::Nearest) ? 1U : exp0;

      LIBC_NAMESPACE::fputil::clear_except(FE_ALL_EXCEPT);
      RoundingIncrements actual =
          call_rounding_increments<EvalT, RaiseInexact>(sign);
      EXPECT_EQ(actual.inc0, exp0);
      EXPECT_EQ(actual.inc1, exp1);
#ifndef LIBC_MATH_HAS_NO_EXCEPT
      if (math_errhandling & MATH_ERREXCEPT) {
        int raised = LIBC_NAMESPACE::fputil::test_except(IEEE_EXCEPT);
        if constexpr (RaiseInexact) {
          EXPECT_EQ(raised, FE_INEXACT);
        } else {
#ifdef LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
          EXPECT_EQ(raised, 0);
#else
          EXPECT_EQ(raised & ~FE_INEXACT, 0);
#endif // LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
        }
      }
#endif // !LIBC_MATH_HAS_NO_EXCEPT
    }
  }
}

TEST_F(LlvmLibcNarrowingAndHypotBoundaryTest, RoundingIncrementsAllModes) {
  check_rounding_increments_eval<void, /*RaiseInexact=*/true>();
  check_rounding_increments_eval<void, /*RaiseInexact=*/false>();
  check_rounding_increments_eval<float, /*RaiseInexact=*/true>();
  check_rounding_increments_eval<float, /*RaiseInexact=*/false>();
  check_rounding_increments_eval<double, /*RaiseInexact=*/true>();
  check_rounding_increments_eval<double, /*RaiseInexact=*/false>();
}

#ifdef LIBC_TEST_FTZ_DAZ
TEST_F(LlvmLibcNarrowingAndHypotBoundaryTest, RoundingIncrementFTZDAZ) {
  const unsigned modes[] = {
      LIBC_NAMESPACE::testing::FTZ, LIBC_NAMESPACE::testing::DAZ,
      LIBC_NAMESPACE::testing::FTZ | LIBC_NAMESPACE::testing::DAZ};
  for (unsigned mode : modes) {
    LIBC_NAMESPACE::testing::ModifyMXCSR mxcsr(mode);
    EXPECT_EQ(rounding_increment<float>(false, false, false, Sign::POS), 0U);
    EXPECT_EQ(rounding_increment<float>(false, true, false, Sign::POS), 0U);
    EXPECT_EQ(rounding_increment<float>(true, true, false, Sign::POS), 1U);
    EXPECT_EQ(rounding_increment<float>(false, true, true, Sign::NEG), 1U);
    EXPECT_EQ(rounding_increment<double>(false, false, false, Sign::POS), 0U);
    EXPECT_EQ(rounding_increment<double>(false, true, false, Sign::POS), 0U);
    EXPECT_EQ(rounding_increment<double>(true, true, false, Sign::POS), 1U);
    EXPECT_EQ(rounding_increment<double>(false, true, true, Sign::NEG), 1U);

    RoundingIncrements fpos = rounding_increments<float>(Sign::POS);
    RoundingIncrements fneg = rounding_increments<float>(Sign::NEG);
    RoundingIncrements dpos = rounding_increments<double>(Sign::POS);
    RoundingIncrements dneg = rounding_increments<double>(Sign::NEG);
    EXPECT_EQ(fpos.inc0, 0U);
    EXPECT_EQ(fpos.inc1, 1U);
    EXPECT_EQ(fneg.inc0, 0U);
    EXPECT_EQ(fneg.inc1, 1U);
    EXPECT_EQ(dpos.inc0, 0U);
    EXPECT_EQ(dpos.inc1, 1U);
    EXPECT_EQ(dneg.inc0, 0U);
    EXPECT_EQ(dneg.inc1, 1U);
  }
}
#endif // LIBC_TEST_FTZ_DAZ
