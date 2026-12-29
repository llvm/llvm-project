//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___ALGORITHM_PARTITION_H
#define _LIBCPP___ALGORITHM_PARTITION_H

#include <__algorithm/iterator_operations.h>
#include <__config>
#include <__iterator/iterator_traits.h>
#include <__type_traits/enable_if.h>
#include <__type_traits/is_trivially_assignable.h>
#include <__type_traits/is_trivially_constructible.h>
#include <__type_traits/is_trivially_copyable.h>
#include <__type_traits/remove_cvref.h>
#include <__utility/move.h>
#include <__utility/pair.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

template <class _Predicate, class _AlgPolicy, class _ForwardIterator, class _Sentinel>
_LIBCPP_CONSTEXPR_SINCE_CXX20 pair<_ForwardIterator, _ForwardIterator>
__partition_impl(_ForwardIterator __first, _Sentinel __last, _Predicate __pred, forward_iterator_tag) {
  while (true) {
    if (__first == __last)
      return std::make_pair(__first, __first);
    if (!__pred(*__first))
      break;
    ++__first;
  }

  _ForwardIterator __p = __first;
  while (++__p != __last) {
    if (__pred(*__p)) {
      _IterOps<_AlgPolicy>::iter_swap(__first, __p);
      ++__first;
    }
  }
  return std::make_pair(std::move(__first), std::move(__p));
}

template <class _Predicate, class _AlgPolicy, class _BidirectionalIterator, class _Sentinel>
_LIBCPP_CONSTEXPR_SINCE_CXX20 pair<_BidirectionalIterator, _BidirectionalIterator>
__partition_impl(_BidirectionalIterator __first, _Sentinel __sentinel, _Predicate __pred, bidirectional_iterator_tag) {
  _BidirectionalIterator __original_last = _IterOps<_AlgPolicy>::next(__first, __sentinel);
  _BidirectionalIterator __last          = __original_last;

  while (true) {
    while (true) {
      if (__first == __last)
        return std::make_pair(std::move(__first), std::move(__original_last));
      if (!__pred(*__first))
        break;
      ++__first;
    }
    do {
      if (__first == --__last)
        return std::make_pair(std::move(__first), std::move(__original_last));
    } while (!__pred(*__last));
    _IterOps<_AlgPolicy>::iter_swap(__first, __last);
    ++__first;
  }
}

// Branchless Lomuto partition: [__first, __i) holds the elements that don't satisfy the predicate. Every element is
// swapped with *__first, and __first is only advanced if that element satisfies the predicate.
template <class _AlgPolicy, class _Iterator>
_LIBCPP_CONSTEXPR_SINCE_CXX20 void __partition_step(_Iterator& __first, _Iterator __i, bool __satisfied) {
  typename iterator_traits<_Iterator>::value_type __tmp = _IterOps<_AlgPolicy>::__iter_move(__i);
  *__i                                                  = _IterOps<_AlgPolicy>::__iter_move(__first);
  *__first                                              = std::move(__tmp);
  __first += __satisfied;
}

template <class _Predicate,
          class _AlgPolicy,
          class _Iterator,
          class _Sentinel,
          class _Tp          = typename iterator_traits<_Iterator>::value_type,
          __enable_if_t<__libcpp_is_contiguous_iterator<_Iterator>::value && __is_cheap_to_copy<_Tp> &&
                            is_trivially_move_constructible<_Tp>::value && is_trivially_move_assignable<_Tp>::value,
                        int> = 0>
_LIBCPP_CONSTEXPR_SINCE_CXX20 pair<_Iterator, _Iterator>
__partition_impl(_Iterator __first, _Sentinel __sentinel, _Predicate __pred, random_access_iterator_tag) {
  _Iterator __last = _IterOps<_AlgPolicy>::next(__first, __sentinel);
  _Iterator __i    = __first;

  // Evaluate the predicate on a whole block before moving any element, since that can be vectorized. Blocks where all
  // the results are the same are then cheap to handle. This isn't worth it for larger types, where fewer elements fit
  // into a vector register.
  if (sizeof(_Tp) <= 4) {
    const int __block_size = 64;
    for (; __last - __i >= __block_size; __i += __block_size) {
      bool __satisfied[__block_size];
      int __count = 0;
      for (int __j = 0; __j != __block_size; ++__j) {
        __satisfied[__j] = static_cast<bool>(__pred(__i[__j]));
        __count += __satisfied[__j];
      }

      if (__count == 0)
        continue; // the block already follows the other elements that don't satisfy the predicate

      if (__count != __block_size) {
        for (int __j = 0; __j != __block_size; ++__j)
          std::__partition_step<_AlgPolicy>(__first, __i + __j, __satisfied[__j]);
      } else if (__first != __i) {
        for (int __j = 0; __j != __block_size; ++__j)
          std::__partition_step<_AlgPolicy>(__first, __i + __j, true);
      } else {
        __first += __block_size; // everything so far satisfies the predicate, so there is nothing to move
      }
    }
  }

  for (; __i != __last; ++__i)
    std::__partition_step<_AlgPolicy>(__first, __i, static_cast<bool>(__pred(*__i)));
  return std::make_pair(std::move(__first), std::move(__last));
}

template <class _AlgPolicy, class _ForwardIterator, class _Sentinel, class _Predicate, class _IterCategory>
inline _LIBCPP_CONSTEXPR_SINCE_CXX20 pair<_ForwardIterator, _ForwardIterator>
__partition(_ForwardIterator __first, _Sentinel __last, _Predicate&& __pred, _IterCategory __iter_category) {
  return std::__partition_impl<__remove_cvref_t<_Predicate>&, _AlgPolicy>(
      std::move(__first), std::move(__last), __pred, __iter_category);
}

template <class _ForwardIterator, class _Predicate>
inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _ForwardIterator
partition(_ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) {
  using _IterCategory = typename iterator_traits<_ForwardIterator>::iterator_category;
  auto __result = std::__partition<_ClassicAlgPolicy>(std::move(__first), std::move(__last), __pred, _IterCategory());
  return __result.first;
}

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___ALGORITHM_PARTITION_H
