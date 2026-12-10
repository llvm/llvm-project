//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___ALGORITHM_IS_SORTED_UNTIL_H
#define _LIBCPP___ALGORITHM_IS_SORTED_UNTIL_H

#include <__algorithm/comp.h>
#include <__algorithm/comp_ref_type.h>
#include <__algorithm/unwrap_iter.h>
#include <__config>
#include <__iterator/iterator_traits.h>
#include <__type_traits/desugars_to.h>
#include <__type_traits/integral_constant.h>
#include <__type_traits/is_arithmetic.h>
#include <__type_traits/is_constant_evaluated.h>
#include <__type_traits/is_volatile.h>
#include <__type_traits/remove_reference.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_BEGIN_NAMESPACE_STD

template <class _Compare, class _ForwardIterator>
_LIBCPP_HIDE_FROM_ABI _LIBCPP_CONSTEXPR_SINCE_CXX20 _ForwardIterator
__is_sorted_until_impl(_ForwardIterator __first, _ForwardIterator __last, _Compare __comp, false_type) {
  if (__first != __last) {
    _ForwardIterator __i = __first;
    while (++__i != __last) {
      if (__comp(*__i, *__first))
        return __i;
      __first = __i;
    }
  }
  return __last;
}

template <class _Compare, class _ContiguousIterator>
_LIBCPP_HIDE_FROM_ABI _LIBCPP_CONSTEXPR_SINCE_CXX20 _ContiguousIterator
__is_sorted_until_impl(_ContiguousIterator __first, _ContiguousIterator __last, _Compare __comp, true_type) {
  const int __block_size = 128;
  if (__libcpp_is_constant_evaluated() || (__last - __first) <= __block_size) {
    return std::__is_sorted_until_impl<_Compare>(__first, __last, __comp, false_type());
  }

  auto __u_first       = std::__unwrap_iter(__first);
  auto __u_last        = std::__unwrap_iter(__last);
  auto __block_end     = __u_last - 1 - __block_size;
  auto __has_inversion = [&](decltype(__u_first) __p) {
    bool __unsorted = false;
    for (int __k = 0; __k < __block_size; ++__k)
      __unsorted |= static_cast<bool>(__comp(__p[__k + 1], __p[__k]));
    return __unsorted;
  };

  auto __p = __u_first;
  for (; __p < __block_end; __p += __block_size) {
    if (__has_inversion(__p))
      return __first + (std::__is_sorted_until_impl<_Compare>(__p, __u_last, __comp, false_type()) - __u_first);
  }
  if (!__has_inversion(__block_end))
    return __last;
  return __first + (std::__is_sorted_until_impl<_Compare>(__p, __u_last, __comp, false_type()) - __u_first);
}

template <class _Compare, class _ForwardIterator>
_LIBCPP_HIDE_FROM_ABI _LIBCPP_CONSTEXPR_SINCE_CXX20 _ForwardIterator
__is_sorted_until(_ForwardIterator __first, _ForwardIterator __last, _Compare __comp) {
  using _ValueT = typename iterator_traits<_ForwardIterator>::value_type;
  using _RefT   = __libcpp_remove_reference_t<typename iterator_traits<_ForwardIterator>::reference>;
  using _CanVec =
      integral_constant<bool,
                        __libcpp_is_contiguous_iterator<_ForwardIterator>::value && is_arithmetic<_ValueT>::value &&
                            !is_volatile<_RefT>::value &&
                            (__desugars_to_v<__less_tag, _Compare, _ValueT, _ValueT> ||
                             __desugars_to_v<__greater_tag, _Compare, _ValueT, _ValueT>)>;
  return std::__is_sorted_until_impl<_Compare>(__first, __last, __comp, _CanVec());
}

template <class _ForwardIterator, class _Compare>
[[__nodiscard__]] inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _ForwardIterator
is_sorted_until(_ForwardIterator __first, _ForwardIterator __last, _Compare __comp) {
  return std::__is_sorted_until<__comp_ref_type<_Compare> >(__first, __last, __comp);
}

template <class _ForwardIterator>
[[__nodiscard__]] inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _ForwardIterator
is_sorted_until(_ForwardIterator __first, _ForwardIterator __last) {
  return std::is_sorted_until(__first, __last, __less<>());
}

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP___ALGORITHM_IS_SORTED_UNTIL_H
