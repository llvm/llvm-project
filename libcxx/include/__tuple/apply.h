//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___TUPLE_APPLY_H
#define _LIBCPP___TUPLE_APPLY_H

#include <__config>
#include <__type_traits/remove_cvref.h>
#include <__utility/forward.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

#if _LIBCPP_STD_VER >= 17

_LIBCPP_BEGIN_NAMESPACE_STD

template <class _Func, class _Tuple, class _UnqualTuple = __remove_cvref_t<_Tuple>>
constexpr decltype(auto) apply(_Func&& __func, _Tuple&& __tuple) noexcept(
    noexcept(_UnqualTuple::__apply(std::forward<_Tuple>(__tuple), std::forward<_Func>(__func)))) {
  return _UnqualTuple::__apply(std::forward<_Tuple>(__tuple), std::forward<_Func>(__func));
}

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

#endif // _LIBCPP___TUPLE_APPLY_H
