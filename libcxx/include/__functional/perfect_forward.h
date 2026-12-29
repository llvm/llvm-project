// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___FUNCTIONAL_PERFECT_FORWARD_H
#define _LIBCPP___FUNCTIONAL_PERFECT_FORWARD_H

#include <__config>
#include <__type_traits/enable_if.h>
#include <__type_traits/invoke.h>
#include <__type_traits/is_constructible.h>
#include <__utility/forward.h>
#include <__utility/move.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

#if _LIBCPP_STD_VER >= 17

_LIBCPP_BEGIN_NAMESPACE_STD

template <class _Op, class _BoundArg>
struct __perfect_forward {
private:
  _BoundArg __bound_arg_;

public:
  template <class... _Args, class = enable_if_t<is_constructible_v<_BoundArg, _Args&&...>>>
  explicit constexpr __perfect_forward(_Args&&... __bound_args) : __bound_arg_(std::forward<_Args>(__bound_args)...) {}

  template <class... _Args, enable_if_t<__is_invocable_v<_Op, _BoundArg&, _Args...>, int> = 0>
  constexpr auto operator()(_Args&&... __args) & noexcept(__is_nothrow_invocable_v<_Op, _BoundArg&, _Args...>)
      -> __direct_invoke_result_t<_Op, _BoundArg&, _Args...> {
    return _Op()(__bound_arg_, std::forward<_Args>(__args)...);
  }

  template <class... _Args, enable_if_t<!__is_invocable_v<_Op, _BoundArg&, _Args...>, int> = 0>
  auto operator()(_Args&&...) & = delete;

  template <class... _Args, enable_if_t<__is_invocable_v<_Op, const _BoundArg&, _Args...>, int> = 0>
  constexpr auto
  operator()(_Args&&... __args) const& noexcept(__is_nothrow_invocable_v<_Op, const _BoundArg&, _Args...>)
      -> __direct_invoke_result_t<_Op, const _BoundArg&, _Args...> {
    return _Op()(__bound_arg_, std::forward<_Args>(__args)...);
  }

  template <class... _Args, enable_if_t<!__is_invocable_v<_Op, const _BoundArg&, _Args...>, int> = 0>
  auto operator()(_Args&&...) const& = delete;

  template <class... _Args, enable_if_t<__is_invocable_v<_Op, _BoundArg&&, _Args...>, int> = 0>
  constexpr auto operator()(_Args&&... __args) && noexcept(__is_nothrow_invocable_v<_Op, _BoundArg&&, _Args...>)
      -> __direct_invoke_result_t<_Op, _BoundArg&&, _Args...> {
    return _Op()(std::move(__bound_arg_), std::forward<_Args>(__args)...);
  }

  template <class... _Args, enable_if_t<!__is_invocable_v<_Op, _BoundArg&&, _Args...>, int> = 0>
  auto operator()(_Args&&...) && = delete;

  template <class... _Args, enable_if_t<__is_invocable_v<_Op, const _BoundArg&&, _Args...>, int> = 0>
  constexpr auto
  operator()(_Args&&... __args) const&& noexcept(__is_nothrow_invocable_v<_Op, const _BoundArg&&, _Args...>)
      -> __direct_invoke_result_t<_Op, const _BoundArg&&, _Args...> {
    return _Op()(std::move(__bound_arg_), std::forward<_Args>(__args)...);
  }

  template <class... _Args, enable_if_t<!__is_invocable_v<_Op, const _BoundArg&&, _Args...>, int> = 0>
  auto operator()(_Args&&...) const&& = delete;
};

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___FUNCTIONAL_PERFECT_FORWARD_H
