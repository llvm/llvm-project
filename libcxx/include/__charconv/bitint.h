//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___CHARCONV_BITINT_H
#define _LIBCPP___CHARCONV_BITINT_H

#include <__config>
#include <__cstddef/size_t.h>
#include <cstdint>
#include <limits>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

#if _LIBCPP_STD_VER >= 17

namespace __itoa {

struct _LIBCPP_HIDDEN __base_chunk {
  uint32_t __base_power;
  int __digits_per_chunk;
};

inline _LIBCPP_CONSTEXPR_SINCE_CXX23 __base_chunk __make_base_chunk(uint32_t __base) {
  __base_chunk __result{__base, 1};
  while (__result.__base_power <= numeric_limits<uint32_t>::max() / __base) {
    __result.__base_power *= __base;
    ++__result.__digits_per_chunk;
  }
  return __result;
}

// Arithmetic adapters avoid depending on _BitInt padding or byte order.
template <class _Tp>
_LIBCPP_CONSTEXPR_SINCE_CXX23 void __bitint_to_limbs(_Tp __value, uint32_t* __limbs) {
  constexpr size_t __count = (numeric_limits<_Tp>::digits + 31) / 32;
  for (size_t __i = 0; __i != __count; ++__i) {
    __limbs[__i] = static_cast<uint32_t>(__value);
    __value >>= 32;
  }
}

template <class _Tp>
_LIBCPP_CONSTEXPR_SINCE_CXX23 _Tp __bitint_from_limbs(const uint32_t* __limbs) {
  _Tp __value = 0;
  for (size_t __i = (numeric_limits<_Tp>::digits + 31) / 32; __i != 0; --__i) {
    __value <<= 32;
    __value |= __limbs[__i - 1];
  }
  return __value;
}

} // namespace __itoa

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___CHARCONV_BITINT_H
