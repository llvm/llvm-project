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

#if _LIBCPP_STD_VER >= 17

_LIBCPP_BEGIN_NAMESPACE_STD

namespace __itoa {

struct _LIBCPP_HIDDEN __base_chunk {
  uint32_t __base_power;
  int __digits_per_chunk;
};

// A chunk groups k digits, using the largest base^k that fits in uint32_t (10^9 for decimal).
// Limb multiplication and division then need only uint64_t intermediates.
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 __base_chunk __make_base_chunk(uint32_t __base) {
  __base_chunk __result{__base, 1};
  while (__result.__base_power <= numeric_limits<uint32_t>::max() / __base) {
    __result.__base_power *= __base;
    ++__result.__digits_per_chunk;
  }
  return __result;
}

// Each limb holds 32 value bits. Arithmetic adapters avoid depending on _BitInt padding or byte order.
template <class _Tp, size_t _Np>
_LIBCPP_CONSTEXPR_SINCE_CXX23 void __bitint_to_limbs(_Tp __value, uint32_t (&__limbs)[_Np]) {
  for (auto& __limb : __limbs) {
    __limb = static_cast<uint32_t>(__value);
    __value >>= 32;
  }
}

template <class _Tp, size_t _Np>
_LIBCPP_CONSTEXPR_SINCE_CXX23 _Tp __bitint_from_limbs(const uint32_t (&__limbs)[_Np]) {
  _Tp __value = 0;
  for (size_t __i = _Np; __i != 0; --__i) {
    __value <<= 32;
    __value |= __limbs[__i - 1];
  }
  return __value;
}

} // namespace __itoa

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___CHARCONV_BITINT_H
