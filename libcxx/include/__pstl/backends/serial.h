// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___PSTL_BACKENDS_SERIAL_H
#define _LIBCPP___PSTL_BACKENDS_SERIAL_H

#include <__algorithm/copy_if.h>
#include <__algorithm/find_end.h>
#include <__algorithm/find_if.h>
#include <__algorithm/for_each.h>
#include <__algorithm/includes.h>
#include <__algorithm/inplace_merge.h>
#include <__algorithm/is_heap_until.h>
#include <__algorithm/merge.h>
#include <__algorithm/min_element.h>
#include <__algorithm/minmax_element.h>
#include <__algorithm/mismatch.h>
#include <__algorithm/nth_element.h>
#include <__algorithm/partial_sort.h>
#include <__algorithm/partial_sort_copy.h>
#include <__algorithm/partition.h>
#include <__algorithm/partition_copy.h>
#include <__algorithm/remove_if.h>
#include <__algorithm/reverse.h>
#include <__algorithm/rotate.h>
#include <__algorithm/search.h>
#include <__algorithm/search_n.h>
#include <__algorithm/set_difference.h>
#include <__algorithm/set_intersection.h>
#include <__algorithm/set_symmetric_difference.h>
#include <__algorithm/set_union.h>
#include <__algorithm/shift_left.h>
#include <__algorithm/shift_right.h>
#include <__algorithm/stable_partition.h>
#include <__algorithm/stable_sort.h>
#include <__algorithm/swap_ranges.h>
#include <__algorithm/transform.h>
#include <__algorithm/unique.h>
#include <__algorithm/unique_copy.h>
#include <__config>
#include <__memory/uninitialized_algorithms.h>
#include <__numeric/transform_exclusive_scan.h>
#include <__numeric/transform_inclusive_scan.h>
#include <__numeric/transform_reduce.h>
#include <__optional/optional.h>
#include <__pstl/backend_fwd.h>
#include <__utility/empty.h>
#include <__utility/forward.h>
#include <__utility/move.h>
#include <__utility/pair.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

#if _LIBCPP_STD_VER >= 17

_LIBCPP_BEGIN_NAMESPACE_STD
namespace __pstl {

//
// This partial PSTL backend runs everything serially.
//
// TODO: Right now, the serial backend must be used with another backend
//       like the "default backend" because it doesn't implement all the
//       necessary PSTL operations. It would be better to dispatch all
//       algorithms to their serial counterpart directly, since this can
//       often be more efficient than the "default backend"'s implementation
//       if we end up running serially anyways.
//

template <class _ExecutionPolicy>
struct __find_end<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryPredicate>
  optional<_ForwardIterator1>
  operator()(_Policy&&,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _ForwardIterator2 __last2,
             _BinaryPredicate __pred) const noexcept {
    return std::find_end(
        std::move(__first1), std::move(__last1), std::move(__first2), std::move(__last2), std::move(__pred));
  }
};

template <class _ExecutionPolicy>
struct __find_if<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Pred>
  optional<_ForwardIterator>
  operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Pred&& __pred) const noexcept {
    return std::find_if(std::move(__first), std::move(__last), std::forward<_Pred>(__pred));
  }
};

template <class _ExecutionPolicy>
struct __mismatch<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Predicate>
  optional<pair<_ForwardIterator1, _ForwardIterator2>>
  operator()(_Policy&&,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _ForwardIterator2 __last2,
             _Predicate&& __pred) const noexcept {
    return std::mismatch(
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        std::move(__last2),
        std::forward<_Predicate>(__pred));
  }
};

template <class _ExecutionPolicy>
struct __for_each<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Function>
  optional<__empty>
  operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Function&& __func) const noexcept {
    std::for_each(std::move(__first), std::move(__last), std::forward<_Function>(__func));
    return __empty{};
  }
};

template <class _ExecutionPolicy>
struct __inplace_merge<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _BidirectionalIterator, class _Comp>
  _LIBCPP_HIDE_FROM_ABI optional<__empty>
  operator()(_Policy&&,
             _BidirectionalIterator __first,
             _BidirectionalIterator __middle,
             _BidirectionalIterator __last,
             _Comp __comp) const noexcept {
    std::inplace_merge(std::move(__first), std::move(__middle), std::move(__last), std::move(__comp));
    return __empty{};
  }
};

template <class _ExecutionPolicy>
struct __is_heap_until<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _RandomAccessIterator, class _Comp>
  optional<_RandomAccessIterator>
  operator()(_Policy&&, _RandomAccessIterator __first, _RandomAccessIterator __last, _Comp __comp) const noexcept {
    return std::is_heap_until(std::move(__first), std::move(__last), std::move(__comp));
  }
};

template <class _ExecutionPolicy>
struct __merge<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Comp>
  optional<_ForwardOutIterator> operator()(
      _Policy&&,
      _ForwardIterator1 __first1,
      _ForwardIterator1 __last1,
      _ForwardIterator2 __first2,
      _ForwardIterator2 __last2,
      _ForwardOutIterator __outit,
      _Comp&& __comp) const noexcept {
    return std::merge(
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        std::move(__last2),
        std::move(__outit),
        std::forward<_Comp>(__comp));
  }
};

template <class _ExecutionPolicy>
struct __min_element<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Compare>
  optional<_ForwardIterator>
  operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Compare __comp) const noexcept {
    return std::min_element(std::move(__first), std::move(__last), std::move(__comp));
  }
};

template <class _ExecutionPolicy>
struct __minmax_element<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Compare>
  optional<pair<_ForwardIterator, _ForwardIterator>>
  operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Compare __comp) const noexcept {
    return std::minmax_element(std::move(__first), std::move(__last), std::move(__comp));
  }
};

template <class _ExecutionPolicy>
struct __nth_element<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _RandomAccessIterator, class _Comp>
  optional<__empty> operator()(
      _Policy&&, _RandomAccessIterator __first, _RandomAccessIterator __nth, _RandomAccessIterator __last, _Comp __comp)
      const noexcept {
    std::nth_element(std::move(__first), std::move(__nth), std::move(__last), std::move(__comp));
    return __empty{};
  }
};

template <class _ExecutionPolicy>
struct __remove_if<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Predicate>
  optional<_ForwardIterator>
  operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept {
    return std::remove_if(std::move(__first), std::move(__last), std::move(__pred));
  }
};

template <class _ExecutionPolicy>
struct __reverse<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _BidirectionalIterator>
  optional<__empty>
  operator()(_Policy&&, _BidirectionalIterator __first, _BidirectionalIterator __last) const noexcept {
    std::reverse(std::move(__first), std::move(__last));
    return __empty{};
  }
};

template <class _ExecutionPolicy>
struct __rotate<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator>
  optional<_ForwardIterator>
  operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __middle, _ForwardIterator __last) const noexcept {
    return std::rotate(std::move(__first), std::move(__middle), std::move(__last));
  }
};

template <class _ExecutionPolicy>
struct __search<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryPredicate>
  optional<_ForwardIterator1>
  operator()(_Policy&&,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _ForwardIterator2 __last2,
             _BinaryPredicate __pred) const noexcept {
    return std::search(
        std::move(__first1), std::move(__last1), std::move(__first2), std::move(__last2), std::move(__pred));
  }
};

template <class _ExecutionPolicy>
struct __search_n<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Size, class _Tp, class _Predicate>
  optional<_ForwardIterator>
  operator()(_Policy&&,
             _ForwardIterator __first,
             _ForwardIterator __last,
             _Size __count,
             const _Tp& __value,
             _Predicate __pred) const noexcept {
    return std::search_n(std::move(__first), std::move(__last), __count, __value, std::move(__pred));
  }
};

template <class _ExecutionPolicy>
struct __stable_sort<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _RandomAccessIterator, class _Comp>
  optional<__empty>
  operator()(_Policy&&, _RandomAccessIterator __first, _RandomAccessIterator __last, _Comp&& __comp) const noexcept {
    std::stable_sort(std::move(__first), std::move(__last), std::forward<_Comp>(__comp));
    return __empty{};
  }
};

template <class _ExecutionPolicy>
struct __swap_ranges<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2>
  optional<_ForwardIterator2> operator()(
      _Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1, _ForwardIterator2 __first2) const noexcept {
    return std::swap_ranges(std::move(__first1), std::move(__last1), std::move(__first2));
  }
};

template <class _ExecutionPolicy>
struct __transform<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _UnaryOperation>
  optional<_ForwardOutIterator> operator()(
      _Policy&&, _ForwardIterator __first, _ForwardIterator __last, _ForwardOutIterator __outit, _UnaryOperation&& __op)
      const noexcept {
    return std::transform(
        std::move(__first), std::move(__last), std::move(__outit), std::forward<_UnaryOperation>(__op));
  }
};

template <class _ExecutionPolicy>
struct __transform_binary<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy,
            class _ForwardIterator1,
            class _ForwardIterator2,
            class _ForwardOutIterator,
            class _BinaryOperation>
  optional<_ForwardOutIterator>
  operator()(_Policy&&,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _ForwardOutIterator __outit,
             _BinaryOperation&& __op) const noexcept {
    return std::transform(
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        std::move(__outit),
        std::forward<_BinaryOperation>(__op));
  }
};

template <class _ExecutionPolicy>
struct __transform_exclusive_scan<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy,
            class _ForwardIterator1,
            class _ForwardIterator2,
            class _Tp,
            class _BinaryOperation,
            class _UnaryOperation>
  optional<_ForwardIterator2> operator()(
      _Policy&&,
      _ForwardIterator1 __first,
      _ForwardIterator1 __last,
      _ForwardIterator2 __result,
      _Tp __init,
      _BinaryOperation __reduce,
      _UnaryOperation __transform) const noexcept {
    return std::transform_exclusive_scan(
        std::move(__first),
        std::move(__last),
        std::move(__result),
        std::move(__init),
        std::move(__reduce),
        std::move(__transform));
  }
};

template <class _ExecutionPolicy>
struct __transform_inclusive_scan_init<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy,
            class _ForwardIterator1,
            class _ForwardIterator2,
            class _BinaryOperation,
            class _UnaryOperation,
            class _Tp>
  optional<_ForwardIterator2> operator()(
      _Policy&&,
      _ForwardIterator1 __first,
      _ForwardIterator1 __last,
      _ForwardIterator2 __result,
      _BinaryOperation __reduce,
      _UnaryOperation __transform,
      _Tp __init) const noexcept {
    return std::transform_inclusive_scan(
        std::move(__first),
        std::move(__last),
        std::move(__result),
        std::move(__reduce),
        std::move(__transform),
        std::move(__init));
  }
};

template <class _ExecutionPolicy>
struct __transform_reduce<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Tp, class _BinaryOperation, class _UnaryOperation>
  optional<_Tp>
  operator()(_Policy&&,
             _ForwardIterator __first,
             _ForwardIterator __last,
             _Tp __init,
             _BinaryOperation&& __reduce,
             _UnaryOperation&& __transform) const noexcept {
    return std::transform_reduce(
        std::move(__first),
        std::move(__last),
        std::move(__init),
        std::forward<_BinaryOperation>(__reduce),
        std::forward<_UnaryOperation>(__transform));
  }
};

template <class _ExecutionPolicy>
struct __transform_reduce_binary<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy,
            class _ForwardIterator1,
            class _ForwardIterator2,
            class _Tp,
            class _BinaryOperation1,
            class _BinaryOperation2>
  optional<_Tp> operator()(
      _Policy&&,
      _ForwardIterator1 __first1,
      _ForwardIterator1 __last1,
      _ForwardIterator2 __first2,
      _Tp __init,
      _BinaryOperation1&& __reduce,
      _BinaryOperation2&& __transform) const noexcept {
    return std::transform_reduce(
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        std::move(__init),
        std::forward<_BinaryOperation1>(__reduce),
        std::forward<_BinaryOperation2>(__transform));
  }
};

template <class _ExecutionPolicy>
struct __uninitialized_copy<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _InputIterator, class _ForwardIterator>
  optional<_ForwardIterator>
  operator()(_Policy&&, _InputIterator __first, _InputIterator __last, _ForwardIterator __result) const noexcept {
    return std::uninitialized_copy(std::move(__first), std::move(__last), std::move(__result));
  }
};

template <class _ExecutionPolicy>
struct __uninitialized_move<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _InputIterator, class _ForwardIterator>
  optional<_ForwardIterator>
  operator()(_Policy&&, _InputIterator __first, _InputIterator __last, _ForwardIterator __result) const noexcept {
    return std::uninitialized_move(std::move(__first), std::move(__last), std::move(__result));
  }
};

template <class _ExecutionPolicy>
struct __includes<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Compare>
  optional<bool>
  operator()(_Policy&&,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _ForwardIterator2 __last2,
             _Compare __comp) const noexcept {
    return std::includes(
        std::move(__first1), std::move(__last1), std::move(__first2), std::move(__last2), std::move(__comp));
  }
};

template <class _ExecutionPolicy>
struct __set_difference<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Compare>
  optional<_ForwardOutIterator> operator()(
      _Policy&&,
      _ForwardIterator1 __first1,
      _ForwardIterator1 __last1,
      _ForwardIterator2 __first2,
      _ForwardIterator2 __last2,
      _ForwardOutIterator __result,
      _Compare __comp) const noexcept {
    return std::set_difference(
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        std::move(__last2),
        std::move(__result),
        std::move(__comp));
  }
};

template <class _ExecutionPolicy>
struct __set_symmetric_difference<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Compare>
  optional<_ForwardOutIterator> operator()(
      _Policy&&,
      _ForwardIterator1 __first1,
      _ForwardIterator1 __last1,
      _ForwardIterator2 __first2,
      _ForwardIterator2 __last2,
      _ForwardOutIterator __result,
      _Compare __comp) const noexcept {
    return std::set_symmetric_difference(
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        std::move(__last2),
        std::move(__result),
        std::move(__comp));
  }
};

template <class _ExecutionPolicy>
struct __set_union<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Compare>
  optional<_ForwardOutIterator> operator()(
      _Policy&&,
      _ForwardIterator1 __first1,
      _ForwardIterator1 __last1,
      _ForwardIterator2 __first2,
      _ForwardIterator2 __last2,
      _ForwardOutIterator __result,
      _Compare __comp) const noexcept {
    return std::set_union(
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        std::move(__last2),
        std::move(__result),
        std::move(__comp));
  }
};

template <class _ExecutionPolicy>
struct __set_intersection<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Compare>
  optional<_ForwardOutIterator> operator()(
      _Policy&&,
      _ForwardIterator1 __first1,
      _ForwardIterator1 __last1,
      _ForwardIterator2 __first2,
      _ForwardIterator2 __last2,
      _ForwardOutIterator __result,
      _Compare __comp) const noexcept {
    return std::set_intersection(
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        std::move(__last2),
        std::move(__result),
        std::move(__comp));
  }
};

template <class _ExecutionPolicy>
struct __partition<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Predicate>
  optional<_ForwardIterator>
  operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept {
    return std::partition(std::move(__first), std::move(__last), std::move(__pred));
  }
};

template <class _ExecutionPolicy>
struct __stable_partition<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _BidirectionalIterator, class _Predicate>
  optional<_BidirectionalIterator> operator()(
      _Policy&&, _BidirectionalIterator __first, _BidirectionalIterator __last, _Predicate __pred) const noexcept {
    return std::stable_partition(std::move(__first), std::move(__last), std::move(__pred));
  }
};

template <class _ExecutionPolicy>
struct __partition_copy<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy,
            class _ForwardIterator,
            class _ForwardOutIterator1,
            class _ForwardOutIterator2,
            class _Predicate>
  optional<pair<_ForwardOutIterator1, _ForwardOutIterator2>>
  operator()(_Policy&&,
             _ForwardIterator __first,
             _ForwardIterator __last,
             _ForwardOutIterator1 __out_true,
             _ForwardOutIterator2 __out_false,
             _Predicate __pred) const noexcept {
    return std::partition_copy(
        std::move(__first), std::move(__last), std::move(__out_true), std::move(__out_false), std::move(__pred));
  }
};

template <class _ExecutionPolicy>
struct __copy_if<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Predicate>
  optional<_ForwardOutIterator> operator()(
      _Policy&&, _ForwardIterator __first, _ForwardIterator __last, _ForwardOutIterator __out_it, _Predicate __pred)
      const noexcept {
    return std::copy_if(std::move(__first), std::move(__last), std::move(__out_it), std::move(__pred));
  }
};

template <class _ExecutionPolicy>
struct __partial_sort<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _RandomAccessIterator, class _Comp>
  _LIBCPP_HIDE_FROM_ABI optional<__empty>
  operator()(_Policy&&,
             _RandomAccessIterator __first,
             _RandomAccessIterator __middle,
             _RandomAccessIterator __last,
             _Comp __comp) const noexcept {
    std::partial_sort(std::move(__first), std::move(__middle), std::move(__last), std::move(__comp));
    return __empty{};
  }
};

template <class _ExecutionPolicy>
struct __partial_sort_copy<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _RandomAccessIterator, class _Comp>
  _LIBCPP_HIDE_FROM_ABI optional<_RandomAccessIterator>
  operator()(_Policy&&,
             _ForwardIterator __first,
             _ForwardIterator __last,
             _RandomAccessIterator __result_first,
             _RandomAccessIterator __result_last,
             _Comp __comp) const noexcept {
    return std::partial_sort_copy(
        std::move(__first), std::move(__last), std::move(__result_first), std::move(__result_last), std::move(__comp));
  }
};

template <class _ExecutionPolicy>
struct __unique<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _BinaryPredicate>
  optional<_ForwardIterator> operator()(
      _Policy&&, _ForwardIterator __first, _ForwardIterator __last, _BinaryPredicate __predicate) const noexcept {
    return std::unique(std::move(__first), std::move(__last), std::move(__predicate));
  }
};

template <class _ExecutionPolicy>
struct __unique_copy<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryPredicate>
  _LIBCPP_HIDE_FROM_ABI optional<_ForwardIterator2>
  operator()(_Policy&&,
             _ForwardIterator1 __first,
             _ForwardIterator1 __last,
             _ForwardIterator2 __result,
             _BinaryPredicate __predicate) const noexcept {
    return std::unique_copy(std::move(__first), std::move(__last), std::move(__result), std::move(__predicate));
  }
};

#  if _LIBCPP_STD_VER >= 20

template <class _ExecutionPolicy>
struct __shift_left<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Distance>
  optional<_ForwardIterator>
  operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Distance __n) const noexcept {
    return std::shift_left(std::move(__first), std::move(__last), __n);
  }
};

template <class _ExecutionPolicy>
struct __shift_right<__serial_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Distance>
  optional<_ForwardIterator>
  operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Distance __n) const noexcept {
    return std::shift_right(std::move(__first), std::move(__last), __n);
  }
};

#  endif // _LIBCPP_STD_VER >= 20

} // namespace __pstl
_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___PSTL_BACKENDS_SERIAL_H
