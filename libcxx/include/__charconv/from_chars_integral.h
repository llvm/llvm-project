// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___CHARCONV_FROM_CHARS_INTEGRAL_H
#define _LIBCPP___CHARCONV_FROM_CHARS_INTEGRAL_H

#include <__assert>
#include <__bit/countr.h>
#include <__charconv/bitint.h>
#include <__charconv/from_chars_result.h>
#include <__charconv/traits.h>
#include <__config>
#include <__cstddef/size_t.h>
#include <__system_error/errc.h>
#include <__type_traits/enable_if.h>
#include <__type_traits/is_integral.h>
#include <__type_traits/is_signed.h>
#include <__type_traits/is_unsigned.h>
#include <__type_traits/make_32_64_or_128_bit.h>
#include <__type_traits/make_unsigned.h>
#include <__utility/checked_int.h>
#include <cstdint>
#include <limits>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

#if _LIBCPP_STD_VER >= 17

from_chars_result from_chars(const char*, const char*, bool, int = 10) = delete;

template <typename _It, typename _Tp, typename _Fn, typename... _Ts>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 from_chars_result
__sign_combinator(_It __first, _It __last, _Tp& __value, _Fn __f, _Ts... __args) {
  using __tl = numeric_limits<_Tp>;
  decltype(std::__to_unsigned_like(__value)) __x;

  bool __neg = (__first != __last && *__first == '-');
  auto __r   = __f(__neg ? __first + 1 : __first, __last, __x, __args...);
  switch (__r.ec) {
  case errc::invalid_argument:
    return {__first, __r.ec};
  case errc::result_out_of_range:
    return __r;
  default:
    break;
  }

  if (__neg) {
    if (__x <= std::__complement(std::__to_unsigned_like(__tl::min()))) {
      __value = std::__complement(__x);
      return __r;
    }
  } else {
    if (__x <= std::__to_unsigned_like(__tl::max())) {
      __value = __x;
      return __r;
    }
  }

  return {__r.ptr, errc::result_out_of_range};
}

template <typename _Tp>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 bool __in_pattern(_Tp __c) {
  return '0' <= __c && __c <= '9';
}

struct _LIBCPP_HIDDEN __in_pattern_result {
  bool __ok;
  int __val;

  explicit _LIBCPP_CONSTEXPR_SINCE_CXX23 operator bool() const { return __ok; }
};

template <typename _Tp>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 __in_pattern_result __in_pattern(_Tp __c, int __base) {
  if (__base <= 10)
    return {'0' <= __c && __c < '0' + __base, __c - '0'};
  else if (std::__in_pattern(__c))
    return {true, __c - '0'};
  else if ('a' <= __c && __c < 'a' + __base - 10)
    return {true, __c - 'a' + 10};
  else
    return {'A' <= __c && __c < 'A' + __base - 10, __c - 'A' + 10};
}

template <typename _It, typename _Tp, typename _Fn, typename... _Ts>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 from_chars_result
__subject_seq_combinator(_It __first, _It __last, _Tp& __value, _Fn __f, _Ts... __args) {
  auto __find_non_zero = [](_It __firstit, _It __lastit) {
    for (; __firstit != __lastit; ++__firstit)
      if (*__firstit != '0')
        break;
    return __firstit;
  };

  auto __p = __find_non_zero(__first, __last);
  if (__p == __last || !std::__in_pattern(*__p, __args...)) {
    if (__p == __first)
      return {__first, errc::invalid_argument};
    else {
      __value = 0;
      return {__p, {}};
    }
  }

  auto __r = __f(__p, __last, __value, __args...);
  if (__r.ec == errc::result_out_of_range) {
    for (; __r.ptr != __last; ++__r.ptr) {
      if (!std::__in_pattern(*__r.ptr, __args...))
        break;
    }
  }

  return __r;
}

template <typename _Tp, __enable_if_t<is_unsigned<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 from_chars_result
__from_chars_atoi(const char* __first, const char* __last, _Tp& __value) {
  using __tx          = __itoa::__traits<_Tp>;
  using __output_type = typename __tx::type;

  return std::__subject_seq_combinator(
      __first, __last, __value, [](const char* __f, const char* __l, _Tp& __val) -> from_chars_result {
        __output_type __a, __b;
        auto __p = __tx::__read(__f, __l, __a, __b);
        if (__p == __l || !std::__in_pattern(*__p)) {
          __output_type __m = numeric_limits<_Tp>::max();
          if (__m >= __a && __m - __a >= __b) {
            __val = __a + __b;
            return {__p, {}};
          }
        }
        return {__p, errc::result_out_of_range};
      });
}

template <typename _Tp, __enable_if_t<is_signed<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 from_chars_result
__from_chars_atoi(const char* __first, const char* __last, _Tp& __value) {
  using __t = decltype(std::__to_unsigned_like(__value));
  return std::__sign_combinator(__first, __last, __value, __from_chars_atoi<__t>);
}

/*
// Code used to generate __from_chars_log2f_lut.
#include <cmath>
#include <format>
#include <iostream>

int main() {
  for (int i = 2; i <= 36; ++i)
    std::cout << std::format("{},\n", log2f(i));
}
*/
/// log2f table for bases [2, 36].
inline constexpr float __from_chars_log2f_lut[35] = {
    1,         1.5849625, 2,         2.321928, 2.5849626, 2.807355, 3,        3.169925,  3.321928,
    3.4594316, 3.5849626, 3.7004397, 3.807355, 3.9068906, 4,        4.087463, 4.169925,  4.2479277,
    4.321928,  4.3923173, 4.4594316, 4.523562, 4.5849624, 4.643856, 4.70044,  4.7548876, 4.807355,
    4.857981,  4.9068904, 4.9541965, 5,        5.044394,  5.087463, 5.129283, 5.169925};

// The first digit is nonzero. Limbs are zero-initialized, least-significant first,
// with room for __bits bits.
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 from_chars_result
__from_chars_limbs(const char* __first, const char* __last, __itoa::__limb_t* __limbs, size_t __bits, uint32_t __base) {
  using __itoa::__double_limb_t;
  using __itoa::__limb_bits;
  using __itoa::__limb_t;
  // Overflow must still report the end of the full digit sequence.
  const char* __end = __first;
  while (__end != __last && std::__in_pattern(*__end, __base))
    ++__end;

  size_t __limb_capacity = (__bits + __limb_bits - 1) / __limb_bits;
  // Power-of-two digits map directly to fixed-width bit groups.
  if ((__base & (__base - 1)) == 0) {
    int __bits_per_digit = std::__countr_zero(__base);
    size_t __digits      = static_cast<size_t>(__end - __first);
    size_t __max_digits  = (__bits + __bits_per_digit - 1) / __bits_per_digit;
    int __leading_bits   = (__bits - 1) % __bits_per_digit + 1;
    // At the maximum digit count, the first digit may have fewer bits available.
    if (__digits > __max_digits ||
        (__digits == __max_digits && std::__in_pattern(*__first, __base).__val >> __leading_bits != 0))
      return {__end, errc::result_out_of_range};
    for (size_t __i = 0; __i != __digits; ++__i) {
      size_t __shift          = __i * __bits_per_digit;
      size_t __limb_index     = __shift / __limb_bits;
      __double_limb_t __digit = static_cast<__limb_t>(std::__in_pattern(*(__end - __i - 1), __base).__val);
      __digit <<= __shift % __limb_bits;
      __limbs[__limb_index] |= static_cast<__limb_t>(__digit);
      if (__limb_index + 1 < __limb_capacity)
        __limbs[__limb_index + 1] |= static_cast<__limb_t>(__digit >> __limb_bits);
    }
    return {__end, {}};
  }

  auto __chunk_base = __itoa::__make_base_chunk(__base);
  size_t __count    = 1;
  for (const char* __p = __first; __p != __end;) {
    // The last chunk may be shorter, so its multiplier depends on the number of digits actually read.
    __limb_t __chunk       = 0;
    __limb_t __chunk_power = 1;
    for (int __i = 0; __i != __chunk_base.__digits_per_chunk && __p != __end; ++__i, ++__p) {
      __chunk = __chunk * __base + std::__in_pattern(*__p, __base).__val;
      __chunk_power *= __base;
    }
    // Each chunk extends the accumulated value: value = value * base^chunk_digits + chunk.
    __double_limb_t __carry = __chunk;
    for (size_t __i = 0; __i != __count; ++__i) {
      __double_limb_t __value = __double_limb_t(__limbs[__i]) * __chunk_power + __carry;
      __limbs[__i]            = static_cast<__limb_t>(__value);
      __carry                 = __value >> __limb_bits;
    }
    if (__carry != 0) {
      if (__count == __limb_capacity)
        return {__end, errc::result_out_of_range};
      __limbs[__count++] = static_cast<__limb_t>(__carry);
    }
  }
  // The value may fit in the limb array yet exceed the destination's declared bit width.
  if (__bits % __limb_bits != 0 && __limbs[__limb_capacity - 1] >> (__bits % __limb_bits) != 0)
    return {__end, errc::result_out_of_range};
  return {__end, {}};
}

template <typename _Tp, __enable_if_t<is_unsigned<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 from_chars_result
__from_chars_integral(const char* __first, const char* __last, _Tp& __value, int __base) {
  if constexpr (__is_wide_bitint_v<_Tp>)
    return std::__subject_seq_combinator(
        __first,
        __last,
        __value,
        [](const char* __p, const char* __end, _Tp& __val, int __b) {
          // Scratch limbs keep the destination unchanged if parsing overflows.
          constexpr size_t __bits = numeric_limits<_Tp>::digits;
          __itoa::__limb_t __limbs[(__bits + __itoa::__limb_bits - 1) / __itoa::__limb_bits] = {};
          auto __result = std::__from_chars_limbs(__p, __end, __limbs, __bits, __b);
          if (__result.ec == errc{})
            __val = __itoa::__bitint_from_limbs<_Tp>(__limbs);
          return __result;
        },
        __base);
  else if (__base == 10)
    return std::__from_chars_atoi(__first, __last, __value);

  return std::__subject_seq_combinator(
      __first,
      __last,
      __value,
      [](const char* __p, const char* __lastp, _Tp& __val, int __b) -> from_chars_result {
        using __tl = numeric_limits<_Tp>;
        // __base is always between 2 and 36 inclusive.
        auto __digits = __tl::digits / __from_chars_log2f_lut[__b - 2];
        _Tp __x = __in_pattern(*__p++, __b).__val, __y = 0;

        for (int __i = 1; __p != __lastp; ++__i, ++__p) {
          if (auto __c = __in_pattern(*__p, __b)) {
            if (__i < __digits - 1)
              __x = __x * __b + __c.__val;
            else {
              auto __res = __checked_int<_Tp>(__x) * static_cast<unsigned char>(__b);
              __x        = __res.__value();
              if (!__res.__overflowed())
                ++__p;
              __y = __c.__val;
              break;
            }
          } else
            break;
        }

        if (__p == __lastp || !__in_pattern(*__p, __b)) {
          if (__tl::max() - __x >= __y) {
            __val = __x + __y;
            return {__p, {}};
          }
        }
        return {__p, errc::result_out_of_range};
      },
      __base);
}

template <typename _Tp, __enable_if_t<is_signed<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 from_chars_result
__from_chars_integral(const char* __first, const char* __last, _Tp& __value, int __base) {
  using __t = decltype(std::__to_unsigned_like(__value));
  return std::__sign_combinator(__first, __last, __value, __from_chars_integral<__t>, __base);
}

template <typename _Tp, __enable_if_t<is_integral<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 from_chars_result
from_chars(const char* __first, const char* __last, _Tp& __value) {
  if constexpr (__is_wide_bitint_v<_Tp>)
    return std::__from_chars_integral(__first, __last, __value, 10);
  else
    return std::__from_chars_atoi(__first, __last, __value);
}

template <typename _Tp, __enable_if_t<is_integral<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 from_chars_result
from_chars(const char* __first, const char* __last, _Tp& __value, int __base) {
  _LIBCPP_ASSERT_UNCATEGORIZED(2 <= __base && __base <= 36, "base not in [2, 36]");
  return std::__from_chars_integral(__first, __last, __value, __base);
}
#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___CHARCONV_FROM_CHARS_INTEGRAL_H
