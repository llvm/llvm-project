// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___FUNCTIONAL_BIND_BACK_H
#define _LIBCPP___FUNCTIONAL_BIND_BACK_H

#include <__config>
#include <__functional/perfect_forward.h>
#include <__tuple/simple_tuple.h>
#include <__type_traits/decay.h>
#include <__utility/forward.h>
#include <__utility/in_place.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_BEGIN_NAMESPACE_STD

#if _LIBCPP_STD_VER >= 20

template <class _Func, class... _BoundArgs>
struct __bind_back_op {
  using _Tuple _LIBCPP_NODEBUG = __simple_tuple<_BoundArgs...>;

  _LIBCPP_NO_UNIQUE_ADDRESS _Func __func_;
  _Tuple __bound_args_;

  template <class _Func2, class... _Args>
  constexpr __bind_back_op(in_place_t, _Func2&& __func, _Args&&... __args)
      : __func_(std::forward<_Func2>(__func)), __bound_args_(std::forward<_Args>(__args)...) {}

  template <class _Self, class... _Args>
  static constexpr auto operator()(_Self&& __self, _Args&&... __args) noexcept(noexcept(_Tuple::__apply_back(
      std::forward<_Self>(__self).__bound_args_, std::forward<_Self>(__self).__func_, std::forward<_Args>(__args)...)))
      -> decltype(_Tuple::__apply_back(std::forward<_Self>(__self).__bound_args_,
                                       std::forward<_Self>(__self).__func_,
                                       std::forward<_Args>(__args)...)) {
    return _Tuple::__apply_back(
        std::forward<_Self>(__self).__bound_args_, std::forward<_Self>(__self).__func_, std::forward<_Args>(__args)...);
  }
};

template <class _Fn, class... _Args>
struct __bind_back_t : __perfect_forward<__bind_back_op<_Fn, _Args...>> {
  using __perfect_forward<__bind_back_op<_Fn, _Args...>>::__perfect_forward;
};

template <class _Fn, class... _Args>
  requires is_constructible_v<decay_t<_Fn>, _Fn> && is_move_constructible_v<decay_t<_Fn>> &&
           (is_constructible_v<decay_t<_Args>, _Args> && ...) && (is_move_constructible_v<decay_t<_Args>> && ...)
constexpr auto __bind_back(_Fn&& __f, _Args&&... __args) noexcept(
    noexcept(__bind_back_t<decay_t<_Fn>, decay_t<_Args>...>(std::forward<_Fn>(__f), std::forward<_Args>(__args)...)))
    -> decltype(__bind_back_t<decay_t<_Fn>, decay_t<_Args>...>(
        std::forward<_Fn>(__f), std::forward<_Args>(__args)...)) {
  return __bind_back_t<decay_t<_Fn>, decay_t<_Args>...>(
      in_place, std::forward<_Fn>(__f), std::forward<_Args>(__args)...);
}

#  if _LIBCPP_STD_VER >= 23
template <class _Fn, class... _Args>
[[nodiscard]] constexpr auto bind_back(_Fn&& __f, _Args&&... __args) {
  static_assert(is_constructible_v<decay_t<_Fn>, _Fn>, "bind_back requires decay_t<F> to be constructible from F");
  static_assert(is_move_constructible_v<decay_t<_Fn>>, "bind_back requires decay_t<F> to be move constructible");
  static_assert((is_constructible_v<decay_t<_Args>, _Args> && ...),
                "bind_back requires all decay_t<Args> to be constructible from respective Args");
  static_assert((is_move_constructible_v<decay_t<_Args>> && ...),
                "bind_back requires all decay_t<Args> to be move constructible");
  return __bind_back_t<decay_t<_Fn>, decay_t<_Args>...>(
      in_place, std::forward<_Fn>(__f), std::forward<_Args>(__args)...);
}
#  endif // _LIBCPP_STD_VER >= 23

#endif // _LIBCPP_STD_VER >= 20

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP___FUNCTIONAL_BIND_BACK_H
