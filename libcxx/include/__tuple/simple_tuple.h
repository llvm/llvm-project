//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___TUPLE_SIMPLE_TUPLE_H
#define _LIBCPP___TUPLE_SIMPLE_TUPLE_H

#include <__config>
#include <__cstddef/size_t.h>
#include <__fwd/get.h>
#include <__fwd/tuple.h>
#include <__memory/allocator_arg_t.h>
#include <__type_traits/conditional.h>
#include <__type_traits/conjunction.h>
#include <__type_traits/copy_cvref.h>
#include <__type_traits/enable_if.h>
#include <__type_traits/invoke.h>
#include <__type_traits/is_constructible.h>
#include <__type_traits/is_empty.h>
#include <__type_traits/is_final.h>
#include <__type_traits/is_nothrow_constructible.h>
#include <__type_traits/is_reference.h>
#include <__type_traits/is_same.h>
#include <__type_traits/is_swappable.h>
#include <__type_traits/reference_constructs_from_temporary.h>
#include <__type_traits/remove_cvref.h>
#include <__utility/forward.h>
#include <__utility/integer_sequence.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

#ifndef _LIBCPP_CXX03_LANG

_LIBCPP_BEGIN_NAMESPACE_STD

// __tuple_leaf

template <size_t _Ip, class _Hp, bool = is_empty<_Hp>::value && !__is_final_v<_Hp> >
class __tuple_leaf;

template <size_t _Ip, class _Hp, bool>
class __tuple_leaf {
public:
  _Hp __value_;

private:
  template <class _Alloc, class... _Args>
  constexpr __tuple_leaf(integral_constant<int, 0>, const _Alloc&, _Args&&... __args)
      : __value_(std::forward<_Args>(__args)...) {}

  template <class _Alloc, class... _Args>
  constexpr __tuple_leaf(integral_constant<int, 1>, const _Alloc& __a, _Args&&... __args)
      : __value_(allocator_arg_t(), __a, std::forward<_Args>(__args)...) {}

  template <class _Alloc, class... _Args>
  constexpr __tuple_leaf(integral_constant<int, 2>, const _Alloc& __a, _Args&&... __args)
      : __value_(std::forward<_Args>(__args)..., __a) {}

public:
  constexpr __tuple_leaf() noexcept(is_nothrow_default_constructible<_Hp>::value) : __value_() {
    static_assert(!is_reference<_Hp>::value, "Attempted to default construct a reference element in a tuple");
  }

  template <class _Alloc>
  constexpr __tuple_leaf(allocator_arg_t, const _Alloc& __alloc)
      : __tuple_leaf(__uses_alloc_ctor<_Hp, _Alloc>(), __alloc) {
    static_assert(!is_reference<_Hp>::value, "Attempted to default construct a reference element in a tuple");
  }

  template <class _Alloc, class _Arg>
  constexpr __tuple_leaf(allocator_arg_t, const _Alloc& __alloc, _Arg&& __arg)
      : __tuple_leaf(__uses_alloc_ctor<_Hp, _Alloc, _Arg>(), __alloc, std::forward<_Arg>(__arg)) {
    static_assert(!__reference_constructs_from_temporary_v<_Hp, _Arg&&>,
                  "Attempted construction of reference element binds to a temporary whose lifetime has ended");
  }

  template <
      class _Tp,
      __enable_if_t<_And<_IsNotSame<__remove_cvref_t<_Tp>, __tuple_leaf>, is_constructible<_Hp, _Tp> >::value, int> = 0>

  _LIBCPP_CONSTEXPR_SINCE_CXX14 explicit __tuple_leaf(_Tp&& __t) noexcept(is_nothrow_constructible<_Hp, _Tp>::value)
      : __value_(std::forward<_Tp>(__t)) {
    static_assert(!__reference_constructs_from_temporary_v<_Hp, _Tp&&>,
                  "Attempted construction of reference element binds to a temporary whose lifetime has ended");
  }
};

template <size_t _Ip, class _Hp>
class __tuple_leaf<_Ip, _Hp, true> {
public:
  _LIBCPP_NO_UNIQUE_ADDRESS _Hp __value_;

private:
  template <class _Alloc, class... _Args>
  constexpr __tuple_leaf(integral_constant<int, 0>, const _Alloc&, _Args&&... __args)
      : __value_(std::forward<_Args>(__args)...) {}

  template <class _Alloc, class... _Args>
  constexpr __tuple_leaf(integral_constant<int, 1>, const _Alloc& __a, _Args&&... __args)
      : __value_(allocator_arg_t(), __a, std::forward<_Args>(__args)...) {}

  template <class _Alloc, class... _Args>
  constexpr __tuple_leaf(integral_constant<int, 2>, const _Alloc& __a, _Args&&... __args)
      : __value_(std::forward<_Args>(__args)..., __a) {}

public:
  constexpr __tuple_leaf() noexcept(is_nothrow_default_constructible<_Hp>::value) {}

  template <class _Alloc>
  constexpr __tuple_leaf(allocator_arg_t, const _Alloc& __alloc)
      : __tuple_leaf(__uses_alloc_ctor<_Hp, _Alloc>(), __alloc) {}

  template <class _Alloc, class _Arg>
  constexpr __tuple_leaf(allocator_arg_t, const _Alloc& __alloc, _Arg&& __arg)
      : __tuple_leaf(__uses_alloc_ctor<_Hp, _Alloc, _Arg>(), __alloc, std::forward<_Arg>(__arg)) {}

  template <class _Tp,
            __enable_if_t< _And< _IsNotSame<__remove_cvref_t<_Tp>, __tuple_leaf>, is_constructible<_Hp, _Tp> >::value,
                           int> = 0>

  _LIBCPP_CONSTEXPR_SINCE_CXX14 explicit __tuple_leaf(_Tp&& __t) noexcept(is_nothrow_constructible<_Hp, _Tp>::value)
      : __value_(std::forward<_Tp>(__t)) {}
};

template <class... _Tp>
_LIBCPP_CONSTEXPR_SINCE_CXX14 void __swallow(_Tp&&...) noexcept {}

// __tuple_impl

template <class _Indx, class... _Tp>
struct __simple_tuple_impl;

struct __value_init {};
struct __from_tuple {};

template <class _Ap, class _Bp>
using __tuple_forward _LIBCPP_NODEBUG = _If<is_lvalue_reference<_Bp>::value, _Bp, __copy_cvref_t<_Ap, _Bp>>;

template <size_t... _Indx, class... _Tp>
struct _LIBCPP_DECLSPEC_EMPTY_BASES
    __simple_tuple_impl<__index_sequence<_Indx...>, _Tp...> : __tuple_leaf<_Indx, _Tp>... {
  constexpr __simple_tuple_impl() noexcept(__all<is_nothrow_default_constructible<_Tp>::value...>::value) {}

  template <class... _Args, __enable_if_t<sizeof...(_Args) == sizeof...(_Tp), int> = 0>
  _LIBCPP_CONSTEXPR_SINCE_CXX14 explicit __simple_tuple_impl(_Args&&... __args)
      : __tuple_leaf<_Indx, _Tp>(std::forward<_Args>(__args))... {}

  template <class _Alloc>

  _LIBCPP_CONSTEXPR_SINCE_CXX14 explicit __simple_tuple_impl(allocator_arg_t, const _Alloc& __alloc, __value_init)
      : __tuple_leaf<_Indx, _Tp>(allocator_arg, __alloc)... {}

  template <class _Alloc, class... _Args, __enable_if_t<sizeof...(_Args) == sizeof...(_Tp), int> = 0>
  _LIBCPP_CONSTEXPR_SINCE_CXX14 explicit __simple_tuple_impl(allocator_arg_t, const _Alloc& __alloc, _Args&&... __args)
      : __tuple_leaf<_Indx, _Tp>(allocator_arg, __alloc, std::forward<_Args>(__args))... {}

  template <class _Tuple>
  _LIBCPP_CONSTEXPR_SINCE_CXX14 __simple_tuple_impl(__from_tuple, _Tuple&& __t) noexcept(
      (__all<is_nothrow_constructible<_Tp, __copy_cvref_t<_Tuple, __tuple_element_t<_Indx, __remove_cvref_t<_Tuple>>>>::
                 value...>::value))
      : __tuple_leaf<_Indx, _Tp>(
            std::forward<__copy_cvref_t<_Tuple, __tuple_element_t<_Indx, __remove_cvref_t<_Tuple>>>>(
                std::get<_Indx>(__t)))... {}

  template <class _Alloc, class _Tuple>
  _LIBCPP_CONSTEXPR_SINCE_CXX14 __simple_tuple_impl(allocator_arg_t, const _Alloc& __a, __from_tuple, _Tuple&& __t)
      : __tuple_leaf<_Indx, _Tp>(
            allocator_arg,
            __a,
            std::forward<__copy_cvref_t<_Tuple, __tuple_element_t<_Indx, __remove_cvref_t<_Tuple>>>>(
                std::get<_Indx>(__t)))... {}

  _LIBCPP_CONSTEXPR_SINCE_CXX14 void swap(__simple_tuple_impl& __t) noexcept(__all<__is_nothrow_swappable_v<_Tp>...>::value) {
    using std::swap;
    ((void)swap(static_cast<__tuple_leaf<_Indx, _Tp>&>(*this).__value_,
                static_cast<__tuple_leaf<_Indx, _Tp>&>(__t).__value_),
     ...);
  }

  _LIBCPP_CONSTEXPR_SINCE_CXX14 void swap(const __simple_tuple_impl& __t) const
      noexcept(__all<__is_nothrow_swappable_v<const _Tp>...>::value) {
    using std::swap;
    ((void)swap(static_cast<const __tuple_leaf<_Indx, _Tp>&>(*this).__value_,
                static_cast<const __tuple_leaf<_Indx, _Tp>&>(__t).__value_),
     ...);
  }

  template <class _Self, class _Func, class... _Args>
  static constexpr __direct_invoke_result_t<_Func, __tuple_forward<_Self, _Tp>..., _Args...>
  __apply(_Self&& __self,
          _Func&& __func,
          _Args&&... __args) noexcept(__is_nothrow_invocable_v<_Func, __tuple_forward<_Self, _Tp>..., _Args...>) {
    return std::__invoke(
        std::forward<_Func>(__func),
        static_cast<__tuple_forward<_Self, _Tp>&&>(
            static_cast<__copy_cvref_t<_Self, __tuple_leaf<_Indx, _Tp>>&&>(__self).__value_)...,
        std::forward<_Args>(__args)...);
  }

  template <class _Self, class _Func, class... _Args>
  static constexpr __direct_invoke_result_t<_Func, _Args..., __tuple_forward<_Self, _Tp>...>
  __apply_back(_Self&& __self,
               _Func&& __func,
               _Args&&... __args) noexcept(__is_nothrow_invocable_v<_Func, _Args..., __tuple_forward<_Self, _Tp>...>) {
    return std::__invoke(
        std::forward<_Func>(__func),
        std::forward<_Args>(__args)...,
        static_cast<__tuple_forward<_Self, _Tp>&&>(
            static_cast<__copy_cvref_t<_Self, __tuple_leaf<_Indx, _Tp>>&&>(__self).__value_)...);
  }
};

template <class... _Args>
using __simple_tuple _LIBCPP_NODEBUG = __simple_tuple_impl<__index_sequence_for<_Args...>, _Args...>;

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_CXX03_LANG

#endif // _LIBCPP___TUPLE_SIMPLE_TUPLE_H
