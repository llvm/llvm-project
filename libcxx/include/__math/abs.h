//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___MATH_ABS_H
#define _LIBCPP___MATH_ABS_H

#include <__config>
#include <__type_traits/enable_if.h>
#include <__type_traits/integer_traits.h>
#include <__type_traits/is_integral.h>
#include <__type_traits/is_same.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_BEGIN_NAMESPACE_STD

namespace __math {

// fabs

[[__nodiscard__]] inline float fabs(float __x) _NOEXCEPT { return __builtin_fabsf(__x); }

template <class = int>
[[__nodiscard__]] double fabs(double __x) _NOEXCEPT {
  return __builtin_fabs(__x);
}

[[__nodiscard__]] inline long double fabs(long double __x) _NOEXCEPT { return __builtin_fabsl(__x); }

template <class _A1, __enable_if_t<is_integral<_A1>::value, int> = 0>
[[__nodiscard__]] inline double fabs(_A1 __x) _NOEXCEPT {
  return __builtin_fabs((double)__x);
}

// abs

[[__nodiscard__]] inline float abs(float __x) _NOEXCEPT { return __builtin_fabsf(__x); }
[[__nodiscard__]] inline double abs(double __x) _NOEXCEPT { return __builtin_fabs(__x); }

[[__nodiscard__]] inline long double abs(long double __x) _NOEXCEPT { return __builtin_fabsl(__x); }

template <class = int>
[[__nodiscard__]] inline int abs(int __x) _NOEXCEPT {
  return __builtin_abs(__x);
}

template <class = int>
[[__nodiscard__]] inline long abs(long __x) _NOEXCEPT {
  return __builtin_labs(__x);
}

template <class = int>
[[__nodiscard__]] inline long long abs(long long __x) _NOEXCEPT {
  return __builtin_llabs(__x);
}

// Extension: extended signed integer types (__int128, signed _BitInt(N)) get a same-type abs.
// Naming no target-dependent type keeps this declaration valid on targets that reject _BitInt.
template <
    class _Tp,
    __enable_if_t<__is_signed_integer_v<_Tp> && !is_same<_Tp, signed char>::value && !is_same<_Tp, short>::value &&
                      !is_same<_Tp, int>::value && !is_same<_Tp, long>::value && !is_same<_Tp, long long>::value,
                  int> = 0>
[[__nodiscard__]] _LIBCPP_HIDE_FROM_ABI _Tp abs(_Tp __x) _NOEXCEPT {
  return __x < 0 ? -__x : __x;
}

} // namespace __math

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP___MATH_ABS_H
