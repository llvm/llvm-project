// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___ALGORITHM_ADJACENT_FIND_H
#define _LIBCPP___ALGORITHM_ADJACENT_FIND_H

#include <__algorithm/comp.h>
#include <__algorithm/unwrap_range.h>
#include <__config>
#include <__functional/identity.h>
#include <__type_traits/conditional.h>
#include <__type_traits/desugars_to.h>
#include <__type_traits/enable_if.h>
#include <__type_traits/invoke.h>
#include <__type_traits/is_arithmetic.h>
#include <__type_traits/is_constant_evaluated.h>
#include <__type_traits/is_volatile.h>
#include <__type_traits/remove_const.h>
#include <__utility/forward.h>
#include <__utility/move.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

template <class _Iter, class _Sent, class _Pred, class _Proj>
[[__nodiscard__]] inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _Iter
__adjacent_find_loop(_Iter __first, _Sent __last, _Pred& __pred, _Proj& __proj) {
  if (__first == __last)
    return __first;

  _Iter __i = __first;
  while (++__i != __last) {
    if (std::__invoke(__pred, std::__invoke(__proj, *__first), std::__invoke(__proj, *__i)))
      return __first;
    __first = __i;
  }
  return __i;
}

template <class _Iter, class _Sent, class _Pred, class _Proj>
[[__nodiscard__]] inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _Iter
__adjacent_find_impl(_Iter __first, _Sent __last, _Pred& __pred, _Proj& __proj) {
  return std::__adjacent_find_loop(std::move(__first), std::move(__last), __pred, __proj);
}

// Swaps the order of the arguments passed to the wrapped comparator.
template <class _Comp>
struct __flip_comp {
  _Comp __comp_;

  template <class _Tp, class _Up>
  _LIBCPP_CONSTEXPR_SINCE_CXX14 bool operator()(_Tp&& __lhs, _Up&& __rhs) {
    return static_cast<bool>(std::__invoke(__comp_, std::forward<_Up>(__rhs), std::forward<_Tp>(__lhs)));
  }
};

template <class _Comp, class _Tp, class _Up>
inline const bool __desugars_to_v<__less_tag, __flip_comp<_Comp>, _Tp, _Up> =
    __desugars_to_v<__greater_tag, _Comp, _Up, _Tp>;

template <class _Comp, class _Tp, class _Up>
inline const bool __desugars_to_v<__greater_tag, __flip_comp<_Comp>, _Tp, _Up> =
    __desugars_to_v<__less_tag, _Comp, _Up, _Tp>;

template <class _Pred, class _Tp>
[[__nodiscard__]] inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _Tp* __adjacent_find_vectorized(_Tp* __first, _Tp* __last) {
  const int __block_size = 32;
  _Tp* __block_end       = __last - 1 - __block_size;
  _Tp* __p               = __first;
  for (bool __done = false; !__done;) {
    bool __found = false;
    for (int __k = 0; __k < __block_size; ++__k)
      __found |= _Pred()(__p[__k], __p[__k + 1]);
    if (__found) {
      for (_Tp* __i = __p; ++__i != __last; __p = __i)
        if (_Pred()(*__p, *__i))
          return __p;
      return __last;
    }
    __done = (__p >= __block_end);
    __p    = (__block_end - __p > __block_size) ? __p + __block_size : __block_end;
  }
  return __last;
}

template <class _Tp,
          class _Pred,
          class _Proj,
          class _ValueT      = typename remove_const<_Tp>::type,
          __enable_if_t<is_arithmetic<_ValueT>::value && !is_volatile<_Tp>::value && __is_identity<_Proj>::value &&
                            (__desugars_to_v<__equal_tag, _Pred, _ValueT, _ValueT> ||
                             __desugars_to_v<__less_tag, _Pred, _ValueT, _ValueT> ||
                             __desugars_to_v<__greater_tag, _Pred, _ValueT, _ValueT>),
                        int> = 0>
[[__nodiscard__]] inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _Tp*
__adjacent_find_impl(_Tp* __first, _Tp* __last, _Pred& __pred, _Proj& __proj) {
  using _VecPred = __conditional_t<
      __desugars_to_v<__equal_tag, _Pred, _ValueT, _ValueT>,
      __equal_to,
      __conditional_t<__desugars_to_v<__less_tag, _Pred, _ValueT, _ValueT>, __less<>, __flip_comp<__less<> > > >;
  if (!__libcpp_is_constant_evaluated() && (__last - __first) > 32)
    return std::__adjacent_find_vectorized<_VecPred>(__first, __last);
  return std::__adjacent_find_loop(__first, __last, __pred, __proj);
}

template <class _Iter, class _Sent, class _Pred, class _Proj>
[[__nodiscard__]] inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _Iter
__adjacent_find(_Iter __first, _Sent __last, _Pred& __pred, _Proj& __proj) {
  auto __range = std::__unwrap_range(__first, std::move(__last));
  auto __res   = std::__adjacent_find_impl(std::move(__range.first), std::move(__range.second), __pred, __proj);
  return std::__rewrap_range<_Sent>(std::move(__first), std::move(__res));
}

template <class _ForwardIterator, class _BinaryPredicate>
[[__nodiscard__]] inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _ForwardIterator
adjacent_find(_ForwardIterator __first, _ForwardIterator __last, _BinaryPredicate __pred) {
  __identity __proj;
  return std::__adjacent_find(std::move(__first), std::move(__last), __pred, __proj);
}

template <class _ForwardIterator>
[[__nodiscard__]] inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _ForwardIterator
adjacent_find(_ForwardIterator __first, _ForwardIterator __last) {
  return std::adjacent_find(std::move(__first), std::move(__last), __equal_to());
}

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___ALGORITHM_ADJACENT_FIND_H
