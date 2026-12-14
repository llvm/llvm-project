//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___BIT_BIT_REPEAT_H
#define _LIBCPP___BIT_BIT_REPEAT_H

#include <__config>
#include <__type_traits/integer_traits.h>
#include <limits>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

#if _LIBCPP_STD_VER >= 29

_LIBCPP_BEGIN_NAMESPACE_STD

template <__unsigned_integer _Tp>
[[nodiscard]] consteval _Tp __bit_repeat_naive(_Tp __t, int __l) {
  _Tp __res = 0;
  for (int __i = 0; __i < numeric_limits<_Tp>::digits; ++__i) {
    __res |= ((__t >> (__i % __l)) & 1) << __i;
  }
  return __res;
}

template <__unsigned_integer _Tp>
[[nodiscard]] constexpr _Tp bit_repeat(_Tp __t, int __l) {
  // Idea: generate a lookup table:
  //   { 0, 0b..1111, 0b..0101, 0b..001001, ... }
  // Repeating any bit-pattern is then a single multiplication with the
  // "repetition constant" from this table.
  static constexpr auto __lookup = [] {
    struct __lookup_table {
      _Tp __elem_[numeric_limits<_Tp>::digits];
    };
    __lookup_table __result{};
    for (size_t __i = 1; __i < numeric_limits<_Tp>::digits; ++__i)
      __result.__elem_[__i] = std::__bit_repeat_naive(_Tp(1), static_cast<int>(__i));
    return __result;
  }();
  if (__l >= numeric_limits<_Tp>::digits)
    return __t;
  _LIBCPP_ASSERT_ARGUMENT_WITHIN_DOMAIN(__l > 0, "Length of bit pattern must be > 0.");
  _Tp __mask = (_Tp(1) << __l) - _Tp(1);
  return __lookup.__elem_[__l] * (__mask & __t);
}

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 29

#endif // _LIBCPP___BIT_BIT_REPEAT_H
