//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___CMATH_LERP_H
#define _LIBCPP___CMATH_LERP_H

#include <__config>
#include <__type_traits/is_arithmetic.h>
#include <__type_traits/is_constant_evaluated.h>
#include <__type_traits/is_same.h>
#include <__type_traits/promote.h>
#include <errno.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

#if _LIBCPP_STD_VER >= 20

_LIBCPP_BEGIN_NAMESPACE_STD

template <typename _Fp>
_LIBCPP_HIDE_FROM_ABI constexpr _Fp __lerp(_Fp __a, _Fp __b, _Fp __t) noexcept {
  if (__builtin_isnan(__a))
    return __a;
  if (__builtin_isnan(__b))
    return __b;
  if (__builtin_isnan(__t))
    return __t;

  if (__a == __b && __builtin_isfinite(__t))
    return __a;

  // Domain errors (C23 7.12.1 / LWG4601):
  // - infinite t (0 * inf or a + inf * (b - a))
  // - oppositely signed infinities (+inf and -inf)
  // - 0 * inf at endpoints (t == 0 with infinite b, or t == 1 with infinite a)
  if (__builtin_isinf(__t) || (__builtin_isinf(__a) && __builtin_isinf(__b) && __a != __b) ||
      (__t == 0 && __builtin_isinf(__b)) || (__t == 1 && __builtin_isinf(__a))) {
#  if defined(math_errhandling) && defined(MATH_ERRNO)
    if (!__libcpp_is_constant_evaluated()) {
      if (math_errhandling & MATH_ERRNO)
        errno = EDOM;
    }
#  endif
    return _Fp(0) * static_cast<_Fp>(__builtin_inf());
  }

  if (__builtin_isinf(__a))
    return (1 - __t) * __a;
  if (__builtin_isinf(__b))
    return __t * __b;

  _Fp __x = _Fp(0);
  if ((__a <= 0 && __b >= 0) || (__a >= 0 && __b <= 0)) {
    __x = __t * __b + (1 - __t) * __a;
  } else if (__t == 1) {
    return __b;
  } else {
    const _Fp __cand = __a + __t * (__b - __a);
    if ((__t > 1) == (__b > __a))
      __x = __b < __cand ? __cand : __b;
    else
      __x = __cand < __b ? __cand : __b;
  }

  // Overflow range error from finite inputs (C23 7.12.1 / LWG4601)
#  if defined(math_errhandling) && defined(MATH_ERRNO)
  if (!__builtin_isfinite(__x)) {
    if (!__libcpp_is_constant_evaluated()) {
      if (math_errhandling & MATH_ERRNO)
        errno = ERANGE;
    }
  }
#  endif
  return __x;
}

inline constexpr float lerp(float __a, float __b, float __t) noexcept { return __lerp(__a, __b, __t); }

inline constexpr double lerp(double __a, double __b, double __t) noexcept { return __lerp(__a, __b, __t); }

inline constexpr long double lerp(long double __a, long double __b, long double __t) noexcept {
  return __lerp(__a, __b, __t);
}

template <class _A1, class _A2, class _A3>
  requires(is_arithmetic_v<_A1> && is_arithmetic_v<_A2> && is_arithmetic_v<_A3>)
inline constexpr __promote_t<_A1, _A2, _A3> lerp(_A1 __a, _A2 __b, _A3 __t) noexcept {
  using __result_type = __promote_t<_A1, _A2, _A3>;
  static_assert(!(
      _IsSame<_A1, __result_type>::value && _IsSame<_A2, __result_type>::value && _IsSame<_A3, __result_type>::value));
  return std::__lerp((__result_type)__a, (__result_type)__b, (__result_type)__t);
}

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 20

#endif // _LIBCPP___CMATH_LERP_H
