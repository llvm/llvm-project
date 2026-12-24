//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Software-emulated IEEE 754 binary16 type Float16.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_FPUTIL_FLOAT16_H
#define LLVM_LIBC_SRC___SUPPORT_FPUTIL_FLOAT16_H

#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/algorithm.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/FEnvImpl.h"
#include "src/__support/FPUtil/FPBits.h"
#include "src/__support/FPUtil/cast.h"
#include "src/__support/FPUtil/comparison_operations.h"
#include "src/__support/FPUtil/dyadic_float.h"
#include "src/__support/FPUtil/generic/add_sub.h"
#include "src/__support/FPUtil/generic/div.h"
#include "src/__support/FPUtil/generic/mul.h"
#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/types.h"
#include "src/__support/sign.h"

namespace LIBC_NAMESPACE_DECL {
namespace fputil {

struct Float16 {
  uint16_t bits;

  LIBC_INLINE Float16() = default;
  LIBC_INLINE constexpr Float16(const Float16 &) = default;
  LIBC_INLINE constexpr Float16(Float16 &&) = default;
  LIBC_INLINE constexpr Float16 &operator=(const Float16 &) = default;
  LIBC_INLINE constexpr Float16 &operator=(Float16 &&) = default;
  LIBC_INLINE ~Float16() = default;

  template <size_t Bits>
  LIBC_INLINE constexpr explicit Float16(const DyadicFloat<Bits> &df)
      : bits(df.template as<Float16, /*ShouldSignalExceptions=*/true>().bits) {}

  template <typename T>
  LIBC_INLINE constexpr explicit Float16(T value)
      : bits(static_cast<uint16_t>(0U)) {
    if constexpr (cpp::is_floating_point_v<T>) {
      bits = fputil::cast<Float16>(value).bits;
    } else if constexpr (cpp::is_integral_v<T> && !cpp::is_same_v<T, bool>) {
      // bool has no unsigned counterpart, so it takes the float path below.
      using UnsignedT = cpp::make_unsigned_t<T>;
      Sign sign = Sign::POS;
      auto unsigned_value = static_cast<UnsignedT>(value);

      if constexpr (cpp::is_signed_v<T>) {
        if (value < 0) {
          sign = Sign::NEG;
          // Negate in the unsigned domain so that the minimum value of T does
          // not overflow.
          unsigned_value = static_cast<UnsignedT>(-unsigned_value);
        }
      }

      // DyadicFloat must be wider than Float16's fraction, which 8-bit integers
      // are not.
      constexpr size_t BITS = cpp::max(cpp::numeric_limits<UnsignedT>::digits,
                                       FPBits<Float16>::STORAGE_LEN);
      fputil::DyadicFloat<BITS> xd(sign, 0, unsigned_value);
      bits = xd.template as<Float16, /*ShouldSignalExceptions=*/true>().bits;

    } else if constexpr (cpp::is_convertible_v<T, Float16>) {
      bits = value.operator Float16().bits;
    } else {
      bits = fputil::cast<Float16>(static_cast<float>(value)).bits;
    }
  }

  template <cpp::enable_if_t<fputil::get_fp_type<float>() ==
                                 fputil::FPType::IEEE754_Binary32,
                             int> = 0>
  LIBC_INLINE constexpr operator float() const {
    return fputil::cast<float>(*this);
  }

  template <typename T, cpp::enable_if_t<cpp::is_integral_v<T>, int> = 0>
  LIBC_INLINE constexpr explicit operator T() const {
    FPBits<Float16> x_bits(*this);
    // Like a native float, any nonzero value (inf and NaN too) is true.
    if constexpr (cpp::is_same_v<T, bool>) {
      return !x_bits.is_zero();
    } else {
      constexpr T MIN_T = cpp::numeric_limits<T>::min();
      constexpr T MAX_T = cpp::numeric_limits<T>::max();
      // Raise FE_INVALID for inf and NaN.
      if (x_bits.is_inf_or_nan()) {
        raise_except_if_required(FE_INVALID);
        return x_bits.is_neg() ? MIN_T : MAX_T;
      }
      int exponent = x_bits.get_explicit_exponent();
      // An unsigned T cannot hold x <= -1; x in (-1, 0] truncates to 0.
      if constexpr (!cpp::is_signed_v<T>) {
        if (x_bits.is_neg()) {
          // get_explicit_exponent() is also 0 for zero, so exclude -0.0.
          if (exponent >= 0 && !x_bits.is_zero())
            raise_except_if_required(FE_INVALID);
          return 0;
        }
      }
      // |x| >= 2^digits(T) does not fit, except for x in (-2^digits(T) - 1,
      // -2^digits(T)] for a signed T, which truncates to the minimum of T.
      constexpr int EXPONENT_LIMIT = cpp::numeric_limits<T>::digits;
      constexpr int FRACTION_LEN = FPBits<Float16>::FRACTION_LEN;
      bool out_of_range = exponent > EXPONENT_LIMIT;
      if (exponent == EXPONENT_LIMIT) {
        if (x_bits.is_pos()) {
          out_of_range = true;
        } else if constexpr (EXPONENT_LIMIT < FRACTION_LEN) {
          // Only fraction bits below 2^0 may be set.
          out_of_range =
              (x_bits.get_mantissa() >> (FRACTION_LEN - EXPONENT_LIMIT)) != 0;
        } else {
          out_of_range = x_bits.get_mantissa() != 0;
        }
      }
      if (out_of_range) {
        raise_except_if_required(FE_INVALID);
        return x_bits.is_neg() ? MIN_T : MAX_T;
      }
      // x is in range and exact in float, so this cast is well defined.
      return static_cast<T>(static_cast<float>(*this));
    }
  }

  LIBC_INLINE constexpr bool operator==(Float16 other) const {
    return fputil::equals(*this, other);
  }

  LIBC_INLINE constexpr bool operator!=(Float16 other) const {
    return !fputil::equals(*this, other);
  }

  LIBC_INLINE constexpr bool operator<(Float16 other) const {
    return fputil::less_than(*this, other);
  }

  LIBC_INLINE constexpr bool operator<=(Float16 other) const {
    return fputil::less_than_or_equals(*this, other);
  }

  LIBC_INLINE constexpr bool operator>(Float16 other) const {
    return fputil::greater_than(*this, other);
  }

  LIBC_INLINE constexpr bool operator>=(Float16 other) const {
    return fputil::greater_than_or_equals(*this, other);
  }

  LIBC_INLINE LIBC_BIT_CAST_CONSTEXPR Float16 operator-() const {
    fputil::FPBits<Float16> result(*this);
    result.set_sign(result.is_pos() ? Sign::NEG : Sign::POS);
    return result.get_val();
  }

  LIBC_INLINE constexpr Float16 operator+(Float16 other) const {
    return fputil::generic::add<Float16>(*this, other);
  }

  LIBC_INLINE constexpr Float16 operator-(Float16 other) const {
    return fputil::generic::sub<Float16>(*this, other);
  }

  LIBC_INLINE constexpr Float16 operator*(Float16 other) const {
    return fputil::generic::mul<Float16>(*this, other);
  }

  LIBC_INLINE constexpr Float16 operator/(Float16 other) const {
    return fputil::generic::div<Float16>(*this, other);
  }

  LIBC_INLINE constexpr Float16 &operator+=(Float16 other) {
    *this = *this + other;
    return *this;
  }

  LIBC_INLINE constexpr Float16 &operator-=(Float16 other) {
    *this = *this - other;
    return *this;
  }

  LIBC_INLINE constexpr Float16 &operator*=(Float16 other) {
    *this = *this * other;
    return *this;
  }

  LIBC_INLINE constexpr Float16 &operator/=(Float16 other) {
    *this = *this / other;
    return *this;
  }
}; // struct Float16

// FPBits and cpp::bit_cast require Float16 to stay a trivial 2-byte value.
static_assert(cpp::is_trivially_constructible<Float16>::value);
static_assert(cpp::is_trivially_copyable<Float16>::value);

} // namespace fputil
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_FPUTIL_FLOAT16_H
