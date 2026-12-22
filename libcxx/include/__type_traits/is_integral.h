//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___TYPE_TRAITS_IS_INTEGRAL_H
#define _LIBCPP___TYPE_TRAITS_IS_INTEGRAL_H

#include <__config>
#include <__type_traits/integral_constant.h>
#include <__type_traits/remove_cv.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_BEGIN_NAMESPACE_STD

#if __has_builtin(__is_integral)

template <class _Tp>
inline const bool __is_integral_v = __is_integral(_Tp);

template <class _Tp>
struct _LIBCPP_NO_SPECIALIZATIONS is_integral : _BoolConstant<__is_integral(_Tp)> {};

#  if _LIBCPP_STD_VER >= 17
template <class _Tp>
_LIBCPP_NO_SPECIALIZATIONS inline constexpr bool is_integral_v = __is_integral(_Tp);
#  endif

#else

// clang-format off
template <class _Tp> inline const bool __is_integral_impl                     = false;
template <>          inline const bool __is_integral_impl<bool>               = true;
template <>          inline const bool __is_integral_impl<char>               = true;
template <>          inline const bool __is_integral_impl<signed char>        = true;
template <>          inline const bool __is_integral_impl<unsigned char>      = true;
#if _LIBCPP_HAS_WIDE_CHARACTERS
template <>          inline const bool __is_integral_impl<wchar_t>            = true;
#endif
#if _LIBCPP_HAS_CHAR8_T
template <>          inline const bool __is_integral_impl<char8_t>            = true;
#endif
template <>          inline const bool __is_integral_impl<char16_t>           = true;
template <>          inline const bool __is_integral_impl<char32_t>           = true;
template <>          inline const bool __is_integral_impl<short>              = true;
template <>          inline const bool __is_integral_impl<unsigned short>     = true;
template <>          inline const bool __is_integral_impl<int>                = true;
template <>          inline const bool __is_integral_impl<unsigned int>       = true;
template <>          inline const bool __is_integral_impl<long>               = true;
template <>          inline const bool __is_integral_impl<unsigned long>      = true;
template <>          inline const bool __is_integral_impl<long long>          = true;
template <>          inline const bool __is_integral_impl<unsigned long long> = true;
#if _LIBCPP_HAS_INT128
template <>          inline const bool __is_integral_impl<__int128_t>         = true;
template <>          inline const bool __is_integral_impl<__uint128_t>        = true;
#endif
// clang-format on

template <class _Tp>
inline const bool __is_integral_v = __is_integral_impl<__remove_cv_t<_Tp> >;

template <class _Tp>
struct is_integral : public _BoolConstant<__is_integral_v<_Tp> > {};

#  if _LIBCPP_STD_VER >= 17
template <class _Tp>
inline constexpr bool is_integral_v = __is_integral_v<_Tp>;
#  endif

#endif // __has_builtin(__is_integral)

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP___TYPE_TRAITS_IS_INTEGRAL_H
