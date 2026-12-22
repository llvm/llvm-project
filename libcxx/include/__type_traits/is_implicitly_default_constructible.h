//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___TYPE_TRAITS_IS_IMPLICITLY_DEFAULT_CONSTRUCTIBLE_H
#define _LIBCPP___TYPE_TRAITS_IS_IMPLICITLY_DEFAULT_CONSTRUCTIBLE_H

#include <__config>
#include <__type_traits/integral_constant.h>
#include <__type_traits/is_constructible.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

#ifndef _LIBCPP_CXX03_LANG

_LIBCPP_BEGIN_NAMESPACE_STD

// First of all, we can't implement this check in C++03 mode because the {}
// default initialization syntax isn't valid.
// Second, we implement the trait in a funny manner with two defaulted template
// arguments to workaround Clang's PR43454.
template <class _Tp>
void __test_implicit_default_constructible(_Tp);

template <class _Tp, class = void, bool = __is_default_constructible_v<_Tp> >
inline const bool __is_implicitly_default_constructible_v = false;

template <class _Tp>
inline const bool __is_implicitly_default_constructible_v<
    _Tp,
    decltype(std::__test_implicit_default_constructible<_Tp const&>({})),
    true> = true;

template <class _Tp>
inline const bool __is_implicitly_default_constructible_v<
    _Tp,
    decltype(std::__test_implicit_default_constructible<_Tp const&>({})),
    false> = false;

template <class _Tp>
using __is_implicitly_default_constructible _LIBCPP_NODEBUG =
    _BoolConstant<__is_implicitly_default_constructible_v<_Tp> >;

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_CXX03_LANG

#endif // _LIBCPP___TYPE_TRAITS_IS_IMPLICITLY_DEFAULT_CONSTRUCTIBLE_H
