// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___CHARCONV_TO_CHARS_INTEGRAL_H
#define _LIBCPP___CHARCONV_TO_CHARS_INTEGRAL_H

#include <__algorithm/copy_n.h>
#include <__algorithm/reverse.h>
#include <__assert>
#include <__bit/bit_log2.h>
#include <__bit/countl.h>
#include <__bit/countr.h>
#include <__charconv/bitint.h>
#include <__charconv/tables.h>
#include <__charconv/to_chars_base_10.h>
#include <__charconv/to_chars_result.h>
#include <__charconv/traits.h>
#include <__config>
#include <__cstddef/ptrdiff_t.h>
#include <__cstddef/size_t.h>
#include <__system_error/errc.h>
#include <__type_traits/enable_if.h>
#include <__type_traits/integral_constant.h>
#include <__type_traits/is_integral.h>
#include <__type_traits/is_same.h>
#include <__type_traits/is_signed.h>
#include <__type_traits/make_32_64_or_128_bit.h>
#include <__type_traits/make_unsigned.h>
#include <__utility/unreachable.h>
#include <cstdint>
#include <limits>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

template <typename _Tp>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 __to_chars_result
__to_chars_itoa(char* __first, char* __last, _Tp __value, false_type);

template <typename _Tp>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 __to_chars_result
__to_chars_itoa(char* __first, char* __last, _Tp __value, true_type) {
  auto __x = std::__to_unsigned_like(__value);
  if (__value < 0 && __first != __last) {
    *__first++ = '-';
    __x        = std::__complement(__x);
  }

  return std::__to_chars_itoa(__first, __last, __x, false_type());
}

template <typename _Tp>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 __to_chars_result
__to_chars_itoa(char* __first, char* __last, _Tp __value, false_type) {
  using __tx  = __itoa::__traits<_Tp>;
  auto __diff = __last - __first;

  if (__tx::digits <= __diff || __tx::__width(__value) <= __diff)
    return {__tx::__convert(__first, __value), errc(0)};
  else
    return {__last, errc::value_too_large};
}

#if _LIBCPP_HAS_INT128
template <>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23
__to_chars_result __to_chars_itoa(char* __first, char* __last, __uint128_t __value, false_type) {
  // When the value fits in 64-bits use the 64-bit code path. This reduces
  // the number of expensive calculations on 128-bit values.
  //
  // NOTE the 128-bit code path requires this optimization.
  if (__value <= numeric_limits<uint64_t>::max())
    return __to_chars_itoa(__first, __last, static_cast<uint64_t>(__value), false_type());

  using __tx  = __itoa::__traits<__uint128_t>;
  auto __diff = __last - __first;

  if (__tx::digits <= __diff || __tx::__width(__value) <= __diff)
    return {__tx::__convert(__first, __value), errc(0)};
  else
    return {__last, errc::value_too_large};
}
#endif

template <class _Tp, __enable_if_t<!is_signed<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23
__to_chars_result __to_chars_integral(char* __first, char* __last, _Tp __value, int __base);

template <class _Tp, __enable_if_t<is_signed<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 __to_chars_result
__to_chars_integral(char* __first, char* __last, _Tp __value, int __base) {
  auto __x = std::__to_unsigned_like(__value);
  if (__value < 0 && __first != __last) {
    *__first++ = '-';
    __x        = std::__complement(__x);
  }

  return std::__to_chars_integral(__first, __last, __x, __base);
}

namespace __itoa {

template <unsigned _Base>
struct _LIBCPP_HIDDEN __integral;

template <>
struct _LIBCPP_HIDDEN __integral<2> {
  template <typename _Tp>
  static _LIBCPP_CONSTEXPR int __width(_Tp __value) _NOEXCEPT {
    // If value == 0 still need one digit. If the value != this has no
    // effect since the code scans for the most significant bit set.
    return numeric_limits<_Tp>::digits - std::__countl_zero(__value | 1);
  }

  template <typename _Tp>
  _LIBCPP_CONSTEXPR_SINCE_CXX23 static __to_chars_result __to_chars(char* __first, char* __last, _Tp __value) {
    ptrdiff_t __cap = __last - __first;
    int __n         = __width(__value);
    if (__n > __cap)
      return {__last, errc::value_too_large};

    __last                   = __first + __n;
    char* __p                = __last;
    const unsigned __divisor = 16;
    while (__value > __divisor) {
      unsigned __c = __value % __divisor;
      __value /= __divisor;
      __p -= 4;
      std::copy_n(&__base_2_lut[4 * __c], 4, __p);
    }
    do {
      unsigned __c = __value % 2;
      __value /= 2;
      *--__p = "01"[__c];
    } while (__value != 0);
    return {__last, errc(0)};
  }
};

template <>
struct _LIBCPP_HIDDEN __integral<8> {
  template <typename _Tp>
  static _LIBCPP_CONSTEXPR int __width(_Tp __value) _NOEXCEPT {
    // If value == 0 still need one digit. If the value != this has no
    // effect since the code scans for the most significat bit set.
    return ((numeric_limits<_Tp>::digits - std::__countl_zero(__value | 1)) + 2) / 3;
  }

  template <typename _Tp>
  _LIBCPP_CONSTEXPR_SINCE_CXX23 static __to_chars_result __to_chars(char* __first, char* __last, _Tp __value) {
    ptrdiff_t __cap = __last - __first;
    int __n         = __width(__value);
    if (__n > __cap)
      return {__last, errc::value_too_large};

    __last             = __first + __n;
    char* __p          = __last;
    unsigned __divisor = 64;
    while (__value > __divisor) {
      unsigned __c = __value % __divisor;
      __value /= __divisor;
      __p -= 2;
      std::copy_n(&__base_8_lut[2 * __c], 2, __p);
    }
    do {
      unsigned __c = __value % 8;
      __value /= 8;
      *--__p = "01234567"[__c];
    } while (__value != 0);
    return {__last, errc(0)};
  }
};

template <>
struct _LIBCPP_HIDDEN __integral<16> {
  template <typename _Tp>
  static _LIBCPP_CONSTEXPR int __width(_Tp __value) _NOEXCEPT {
    // If value == 0 still need one digit. If the value != this has no
    // effect since the code scans for the most significat bit set.
    return (numeric_limits<_Tp>::digits - std::__countl_zero(__value | 1) + 3) / 4;
  }

  template <typename _Tp>
  _LIBCPP_CONSTEXPR_SINCE_CXX23 static __to_chars_result __to_chars(char* __first, char* __last, _Tp __value) {
    ptrdiff_t __cap = __last - __first;
    int __n         = __width(__value);
    if (__n > __cap)
      return {__last, errc::value_too_large};

    __last             = __first + __n;
    char* __p          = __last;
    unsigned __divisor = 256;
    while (__value > __divisor) {
      unsigned __c = __value % __divisor;
      __value /= __divisor;
      __p -= 2;
      std::copy_n(&__base_16_lut[2 * __c], 2, __p);
    }
    if (__first != __last)
      do {
        unsigned __c = __value % 16;
        __value /= 16;
        *--__p = "0123456789abcdef"[__c];
      } while (__value != 0);
    return {__last, errc(0)};
  }
};

} // namespace __itoa

template <unsigned _Base, typename _Tp, __enable_if_t<(sizeof(_Tp) >= sizeof(unsigned)), int> = 0>
_LIBCPP_CONSTEXPR_SINCE_CXX23 __to_chars_result __to_chars_integral(char* __first, char* __last, _Tp __value) {
  return __itoa::__integral<_Base>::__to_chars(__first, __last, __value);
}

template <unsigned _Base, typename _Tp, __enable_if_t<(sizeof(_Tp) < sizeof(unsigned)), int> = 0>
_LIBCPP_CONSTEXPR_SINCE_CXX23 __to_chars_result __to_chars_integral(char* __first, char* __last, _Tp __value) {
  return std::__to_chars_integral<_Base>(__first, __last, static_cast<unsigned>(__value));
}

template <typename _Tp>
_LIBCPP_CONSTEXPR_SINCE_CXX23 int __to_chars_integral_width(_Tp __value, unsigned __base) {
  _LIBCPP_ASSERT_INTERNAL(__value >= 0, "The function requires a non-negative value.");

  unsigned __base_2 = __base * __base;
  unsigned __base_3 = __base_2 * __base;
  unsigned __base_4 = __base_2 * __base_2;

  int __r = 0;
  while (true) {
    if (__value < __base)
      return __r + 1;
    if (__value < __base_2)
      return __r + 2;
    if (__value < __base_3)
      return __r + 3;
    if (__value < __base_4)
      return __r + 4;

    __value /= __base_4;
    __r += 4;
  }

  __libcpp_unreachable();
}

template <class _Tp, __enable_if_t<!is_signed<_Tp>::value, int> >
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 __to_chars_result
__to_chars_integral(char* __first, char* __last, _Tp __value, int __base) {
  if (__base == 10) [[likely]]
    return std::__to_chars_itoa(__first, __last, __value, false_type());

  switch (__base) {
  case 2:
    return std::__to_chars_integral<2>(__first, __last, __value);
  case 8:
    return std::__to_chars_integral<8>(__first, __last, __value);
  case 16:
    return std::__to_chars_integral<16>(__first, __last, __value);
  }

  ptrdiff_t __cap = __last - __first;
  int __n         = std::__to_chars_integral_width(__value, __base);
  if (__n > __cap)
    return {__last, errc::value_too_large};

  __last    = __first + __n;
  char* __p = __last;
  do {
    unsigned __c = __value % __base;
    __value /= __base;
    *--__p = "0123456789abcdefghijklmnopqrstuvwxyz"[__c];
  } while (__value != 0);
  return {__last, errc(0)};
}

inline _LIBCPP_CONSTEXPR_SINCE_CXX14 char __hex_to_upper(char __c) {
  switch (__c) {
  case 'a':
    return 'A';
  case 'b':
    return 'B';
  case 'c':
    return 'C';
  case 'd':
    return 'D';
  case 'e':
    return 'E';
  case 'f':
    return 'F';
  }
  return __c;
}

#if _LIBCPP_STD_VER >= 17

// Limbs are least-significant first. Conversion can overwrite them.
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 to_chars_result
__to_chars_limbs(char* __first, char* __last, __itoa::__limb_t* __limbs, size_t __count, uint32_t __base) {
  using __itoa::__double_limb_t;
  using __itoa::__limb_bits;
  using __itoa::__limb_t;
  while (__count > 1 && __limbs[__count - 1] == 0)
    --__count;

  // Power-of-two bases extract fixed-width bit groups, which may span two limbs.
  if ((__base & (__base - 1)) == 0) {
    int __bits_per_digit = std::__countr_zero(__base);
    size_t __bits = (__count - 1) * __limb_bits + std::__bit_log2(static_cast<__limb_t>(__limbs[__count - 1] | 1)) + 1;
    size_t __digits      = (__bits + __bits_per_digit - 1) / __bits_per_digit;
    if (__digits > static_cast<size_t>(__last - __first))
      return {__last, errc::value_too_large};
    for (size_t __i = __digits; __i != 0; --__i) {
      size_t __shift          = (__i - 1) * __bits_per_digit;
      size_t __limb_index     = __shift / __limb_bits;
      __double_limb_t __chunk = __limbs[__limb_index];
      if (__limb_index + 1 < __count)
        __chunk |= __double_limb_t(__limbs[__limb_index + 1]) << __limb_bits;
      *__first++ = "0123456789abcdefghijklmnopqrstuvwxyz"[(__chunk >> (__shift % __limb_bits)) & (__base - 1)];
    }
    return {__first, {}};
  }

  auto __chunk_base = __itoa::__make_base_chunk(__base);
  char* __p         = __first;
  // Long division by base^chunk_digits yields the next least-significant output chunk.
  do {
    __limb_t __remainder = 0;
    for (size_t __i = __count; __i != 0; --__i) {
      __double_limb_t __value = (__double_limb_t(__remainder) << __limb_bits) | __limbs[__i - 1];
      __limbs[__i - 1]        = static_cast<__limb_t>(__value / __chunk_base.__base_power);
      __remainder             = static_cast<__limb_t>(__value % __chunk_base.__base_power);
    }
    while (__count != 0 && __limbs[__count - 1] == 0)
      --__count;
    // All but the most-significant chunk need their full width, including leading zeros.
    int __digits = 0;
    do {
      if (__p == __last)
        return {__last, errc::value_too_large};
      *__p++ = "0123456789abcdefghijklmnopqrstuvwxyz"[__remainder % __base];
      __remainder /= __base;
      ++__digits;
    } while (__remainder != 0 || (__count != 0 && __digits < __chunk_base.__digits_per_chunk));
  } while (__count != 0);
  // Both chunks and their digits were emitted least-significant first.
  std::reverse(__first, __p);
  return {__p, {}};
}

template <class _Tp>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 to_chars_result
__to_chars_bitint(char* __first, char* __last, _Tp __value, uint32_t __base) {
  // Unsigned arithmetic can represent the magnitude of the most-negative signed value.
  auto __magnitude = std::__to_unsigned_like(__value);
  if (__value < 0 && __first != __last) {
    *__first++  = '-';
    __magnitude = std::__complement(__magnitude);
  }
  constexpr size_t __count =
      (numeric_limits<decltype(__magnitude)>::digits + __itoa::__limb_bits - 1) / __itoa::__limb_bits;
  __itoa::__limb_t __limbs[__count] = {};
  __itoa::__bitint_to_limbs(__magnitude, __limbs);
  return std::__to_chars_limbs(__first, __last, __limbs, __count, __base);
}

to_chars_result to_chars(char*, char*, bool, int = 10) = delete;

template <typename _Tp, __enable_if_t<is_integral<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 to_chars_result to_chars(char* __first, char* __last, _Tp __value) {
  if constexpr (__is_wide_bitint_v<_Tp>)
    return std::__to_chars_bitint(__first, __last, __value, 10);
  else
    return std::__to_chars_itoa(
        __first, __last, static_cast<__make_32_64_or_128_bit_t<_Tp>>(__value), is_signed<_Tp>());
}

template <typename _Tp, __enable_if_t<is_integral<_Tp>::value, int> = 0>
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 to_chars_result to_chars(char* __first, char* __last, _Tp __value, int __base) {
  _LIBCPP_ASSERT_UNCATEGORIZED(2 <= __base && __base <= 36, "base not in [2, 36]");

  if constexpr (__is_wide_bitint_v<_Tp>)
    return std::__to_chars_bitint(__first, __last, __value, __base);
  else
    return std::__to_chars_integral(__first, __last, static_cast<__make_32_64_or_128_bit_t<_Tp>>(__value), __base);
}

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___CHARCONV_TO_CHARS_INTEGRAL_H
