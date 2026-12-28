// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___FUNCTIONAL_COMPOSE_H
#define _LIBCPP___FUNCTIONAL_COMPOSE_H

#include <__config>
#include <__functional/invoke.h>
#include <__functional/perfect_forward.h>
#include <__type_traits/decay.h>
#include <__utility/forward.h>
#include <tuple>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

#if _LIBCPP_STD_VER >= 20

_LIBCPP_BEGIN_NAMESPACE_STD

template <class _Func1, class _Func2>
struct __compose_op {
  tuple<_Func1, _Func2> __funcs_;

  template <class _Tuple, class... _Args>
  static constexpr auto operator()(_Tuple&& __funcs, _Args&&... __args) noexcept(noexcept(std::invoke(
      std::get<0>(std::forward<_Tuple>(__funcs).__funcs_),
      std::invoke(std::get<1>(std::forward<_Tuple>(__funcs).__funcs_), std::forward<_Args>(__args)...))))
      -> decltype(std::invoke(
          std::get<0>(std::forward<_Tuple>(__funcs).__funcs_),
          std::invoke(std::get<1>(std::forward<_Tuple>(__funcs).__funcs_), std::forward<_Args>(__args)...))) {
    return std::invoke(
        std::get<0>(std::forward<_Tuple>(__funcs).__funcs_),
        std::invoke(std::get<1>(std::forward<_Tuple>(__funcs).__funcs_), std::forward<_Args>(__args)...));
  }
};

template <class _Fn1, class _Fn2>
struct __compose_t : __perfect_forward<__compose_op<_Fn1, _Fn2>> {
  using __perfect_forward<__compose_op<_Fn1, _Fn2>>::__perfect_forward;
};

template <class _Fn1, class _Fn2>
constexpr auto __compose(_Fn1&& __f1, _Fn2&& __f2) noexcept(
    noexcept(__compose_t<decay_t<_Fn1>, decay_t<_Fn2>>(std::forward<_Fn1>(__f1), std::forward<_Fn2>(__f2))))
    -> decltype(__compose_t<decay_t<_Fn1>, decay_t<_Fn2>>(std::forward<_Fn1>(__f1), std::forward<_Fn2>(__f2))) {
  return __compose_t<decay_t<_Fn1>, decay_t<_Fn2>>(std::forward<_Fn1>(__f1), std::forward<_Fn2>(__f2));
}

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 20

#endif // _LIBCPP___FUNCTIONAL_COMPOSE_H
