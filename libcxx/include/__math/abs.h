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

#if _LIBCPP_HAS_INT128
[[__nodiscard__]] inline __int128_t abs(__int128_t __x) _NOEXCEPT { return __x < 0 ? -__x : __x; }
#endif

#if defined(__BITINT_MAXWIDTH__)
// Extension: signed bit-precise integer types (signed _BitInt(N)) get a same-type abs. Naming no
// target-dependent type keeps the declaration valid on targets where _BitInt itself is rejected.
template <class _Tp, __enable_if_t<__is_bit_precise_signed_integer_v<_Tp>, int> = 0>
[[__nodiscard__]] _LIBCPP_HIDE_FROM_ABI _Tp abs(_Tp __x) _NOEXCEPT {
  return __x < 0 ? -__x : __x;
}
#endif

} // namespace __math

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP___MATH_ABS_H
