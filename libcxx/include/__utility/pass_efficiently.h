// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___UTILITY_PASS_EFFICIENTLY_H
#define _LIBCPP___UTILITY_PASS_EFFICIENTLY_H

#include <__config>
#include <__memory/addressof.h>
#include <__type_traits/enable_if.h>
#include <__type_traits/invoke.h>
#include <__utility/forward.h>
#include <__utility/move.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

template <class _Func, __enable_if_t<!is_rvalue_reference<_Func&&>::value, int> = 0>
void __pass_efficiently(_Func&&) = delete;

template <class _Func, __enable_if_t<sizeof(_Func) <= sizeof(void*) * 4, int> = 0>
_LIBCPP_CONSTEXPR _Func&& __pass_efficiently(_LIBCPP_LIFETIMEBOUND _Func&& __func) {
  return std::move(__func);
}

template <class _Tp>
struct __func_ref {
  _Tp* __val_;

  _LIBCPP_CONSTEXPR __func_ref(_Tp& __v) : __val_(std::addressof(__v)) {}
  __func_ref(const __func_ref&)            = delete;
  __func_ref(__func_ref&&)                 = default;
  __func_ref& operator=(const __func_ref&) = delete;
  __func_ref& operator=(__func_ref&&)      = delete;

  _LIBCPP_CONSTEXPR_SINCE_CXX14 operator _Tp&() & { return *__val_; }
  _LIBCPP_CONSTEXPR_SINCE_CXX14 operator _Tp&&() && { return std::move(*__val_); }

  template <class... _Args>
  _LIBCPP_CONSTEXPR_SINCE_CXX14 __direct_invoke_result_t<_Tp&, _Args...> operator()(_Args&&... __args)
      _NOEXCEPT_(__is_nothrow_invocable_v<_Tp&, _Args...>) {
    return std::__invoke(*__val_, std::forward<_Args>(__args)...);
  }
};

template <class _Func, __enable_if_t<(sizeof(_Func) > sizeof(void*) * 4), int> = 0>
_LIBCPP_CONSTEXPR __func_ref<_Func> __pass_efficiently(_LIBCPP_LIFETIMEBOUND _Func&& __func) {
  return __func_ref<_Func>(__func);
}

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___UTILITY_PASS_EFFICIENTLY_H
