// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___UTILITY_FLIP_COMP_H
#define _LIBCPP___UTILITY_FLIP_COMP_H

#include <__config>
#include <__type_traits/invoke.h>
#include <__utility/forward.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_BEGIN_NAMESPACE_STD

// Swaps the order of the arguments passed to the wrapped comparator.
template <class _Comp>
struct __flip_comp {
  _Comp __comp_;

  template <class _Tp, class _Up>
  _LIBCPP_CONSTEXPR_SINCE_CXX14 bool operator()(_Tp&& __lhs, _Up&& __rhs) {
    return static_cast<bool>(std::__invoke(__comp_, std::forward<_Up>(__rhs), std::forward<_Tp>(__lhs)));
  }
};

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP___UTILITY_FLIP_COMP_H
