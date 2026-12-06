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
#include <__type_traits/conditional.h>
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

#  if _LIBCPP_HAS_INT128
using __limb_t _LIBCPP_NODEBUG        = size_t;
using __double_limb_t _LIBCPP_NODEBUG = __conditional_t<sizeof(size_t) <= sizeof(uint32_t), uint64_t, __uint128_t>;
#  else
// A 64-bit limb needs a 128-bit intermediate, which is not available on every target.
using __limb_t _LIBCPP_NODEBUG        = __conditional_t<sizeof(size_t) <= sizeof(uint32_t), size_t, uint32_t>;
using __double_limb_t _LIBCPP_NODEBUG = uint64_t;
#  endif
inline constexpr size_t __limb_bits = numeric_limits<__limb_t>::digits;

struct _LIBCPP_HIDDEN __base_chunk {
  __limb_t __base_power;
  int __digits_per_chunk;
};

// A chunk groups k digits, using the largest base^k that fits in one limb.
// Products and division intermediates then fit in __double_limb_t.
inline _LIBCPP_CONSTEXPR_SINCE_CXX23 __base_chunk __make_base_chunk(uint32_t __base) {
  __base_chunk __result{static_cast<__limb_t>(__base), 1};
  while (__result.__base_power <= numeric_limits<__limb_t>::max() / __base) {
    __result.__base_power *= __base;
    ++__result.__digits_per_chunk;
  }
  return __result;
}

// Limbs hold consecutive groups of value bits without depending on _BitInt padding or byte order.
template <class _Tp, size_t _Np>
_LIBCPP_CONSTEXPR_SINCE_CXX23 void __bitint_to_limbs(_Tp __value, __limb_t (&__limbs)[_Np]) {
  for (auto& __limb : __limbs) {
    __limb = static_cast<__limb_t>(__value);
    __value >>= __limb_bits;
  }
}

template <class _Tp, size_t _Np>
_LIBCPP_CONSTEXPR_SINCE_CXX23 _Tp __bitint_from_limbs(const __limb_t (&__limbs)[_Np]) {
  _Tp __value = 0;
  for (size_t __i = _Np; __i != 0; --__i) {
    __value <<= __limb_bits;
    __value |= __limbs[__i - 1];
  }
  return __value;
}

} // namespace __itoa

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___CHARCONV_BITINT_H
