//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___ALGORITHM_PARTIAL_SORT_H
#define _LIBCPP___ALGORITHM_PARTIAL_SORT_H

#include <__algorithm/comp.h>
#include <__algorithm/comp_ref_type.h>
#include <__algorithm/iterator_operations.h>
#include <__algorithm/make_heap.h>
#include <__algorithm/sift_down.h>
#include <__algorithm/sort.h>
#include <__algorithm/sort_heap.h>
#include <__algorithm/unwrap_iter.h>
#include <__config>
#include <__debug_utils/randomize_range.h>
#include <__iterator/iterator_traits.h>
#include <__type_traits/is_assignable.h>
#include <__type_traits/is_constant_evaluated.h>
#include <__type_traits/is_constructible.h>
#include <__type_traits/remove_cvref.h>
#include <__utility/move.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

template <class _AlgPolicy, class _Compare, class _RandomAccessIterator, class _Sentinel>
_LIBCPP_HIDE_FROM_ABI _LIBCPP_CONSTEXPR_SINCE_CXX20 _RandomAccessIterator __partial_sort_heap(
    _RandomAccessIterator __first, _RandomAccessIterator __middle, _Sentinel __last, _Compare&& __comp) {
  if (__first == __middle) {
    return _IterOps<_AlgPolicy>::next(__middle, __last);
  }

  std::__make_heap<_AlgPolicy>(__first, __middle, __comp);

  typename iterator_traits<_RandomAccessIterator>::difference_type __len = __middle - __first;
  _RandomAccessIterator __i                                              = __middle;
  for (; __i != __last; ++__i) {
    if (__comp(*__i, *__first)) {
      _IterOps<_AlgPolicy>::iter_swap(__i, __first);
      std::__sift_down<_AlgPolicy, false>(__first, __comp, __len, 0);
    }
  }
  std::__sort_heap<_AlgPolicy>(std::move(__first), std::move(__middle), __comp);

  return __i;
}

template <class _AlgPolicy, class _Compare, class _RandomAccessIterator, class _Sentinel>
_LIBCPP_HIDE_FROM_ABI _LIBCPP_CONSTEXPR_SINCE_CXX20 _RandomAccessIterator __partial_sort_impl(
    _RandomAccessIterator __first, _RandomAccessIterator __middle, _Sentinel __last, _Compare&& __comp) {
  using _Ops   = _IterOps<_AlgPolicy>;
  using _DiffT = typename iterator_traits<_RandomAccessIterator>::difference_type;

  if (__libcpp_is_constant_evaluated()) {
    return std::__partial_sort_heap<_AlgPolicy>(std::move(__first), std::move(__middle), std::move(__last), __comp);
  }

  _RandomAccessIterator __last_iter = _Ops::next(__middle, __last);
  _DiffT __k                        = __middle - __first;
  _DiffT __n                        = __last_iter - __first;

  if (__k < 64 || __k * 32 < __n) {
    return std::__partial_sort_heap<_AlgPolicy>(
        std::move(__first), std::move(__middle), std::move(__last_iter), __comp);
  }

  auto __u_first          = std::__unwrap_iter(__first);
  auto __u_middle         = std::__unwrap_iter(__middle);
  auto __u_last           = std::__unwrap_iter(__last_iter);
  using _Unwrapped        = decltype(__u_first);
  const bool __use_bitset = __use_branchless_sort<__remove_cvref_t<_Compare>, _Unwrapped>;

  // Introselect with branchless partitioning when eligible, sorting finalized left partitions
  // immediately while cache-hot and falling back to __partial_sort_heap on adversarial inputs.
  int __bad_allowed = 4;
  while (__u_last > __u_middle && __u_last - __u_first > 16) {
    _DiffT __len     = __u_last - __u_first;
    _Unwrapped __mid = __u_first + _DiffT(__len / 2);
    _Unwrapped __end = __u_last - _DiffT(1);

    std::__sort3<_AlgPolicy, _Compare>(__u_first, __mid, __end, __comp);
    _Ops::iter_swap(__u_first, __mid);

    _Unwrapped __j =
        (__use_bitset
             ? std::__bitset_partition<_AlgPolicy, _Unwrapped, _Compare>(__u_first, __u_last, __comp)
             : std::__partition_with_equals_on_right<_AlgPolicy, _Unwrapped, _Compare>(__u_first, __u_last, __comp))
            .first;

    if (__j < __u_middle) {
      std::__sort_dispatch<_AlgPolicy>(__u_first, __j, __comp);
      __u_first = __j + _DiffT(1);
      while (__u_first < __u_middle && !__comp(*__j, *__u_first))
        ++__u_first;
      if (__u_first == __u_middle)
        return __last_iter;
    } else {
      __u_last = __j;
      while (__u_last > __u_middle && !__comp(*(__u_last - _DiffT(1)), *__j))
        --__u_last;
      if (__u_last == __u_middle)
        break;
    }

    _DiffT __new_len = __u_last - __u_first;
    if (__new_len > __len - __len / 8) {
      if (--__bad_allowed == 0)
        break;
      _Ops::iter_swap(__u_first, __u_first + _DiffT(__new_len / 4));
      _Ops::iter_swap(__u_last - _DiffT(1), __u_last - _DiffT(1) - _DiffT(__new_len / 4));
    }
  }

  if (__u_last > __u_middle) {
    std::__partial_sort_heap<_AlgPolicy>(__u_first, __u_middle, __u_last, __comp);
  } else {
    std::__sort_dispatch<_AlgPolicy>(__u_first, __u_middle, __comp);
  }
  return __last_iter;
}

template <class _AlgPolicy, class _Compare, class _RandomAccessIterator, class _Sentinel>
_LIBCPP_CONSTEXPR_SINCE_CXX20 _RandomAccessIterator
__partial_sort(_RandomAccessIterator __first, _RandomAccessIterator __middle, _Sentinel __last, _Compare& __comp) {
  if (__first == __middle)
    return _IterOps<_AlgPolicy>::next(__middle, __last);

  std::__debug_randomize_range<_AlgPolicy>(__first, __last);

  auto __last_iter =
      std::__partial_sort_impl<_AlgPolicy>(__first, __middle, __last, static_cast<__comp_ref_type<_Compare> >(__comp));

  std::__debug_randomize_range<_AlgPolicy>(__middle, __last);

  return __last_iter;
}

template <class _RandomAccessIterator, class _Compare>
inline _LIBCPP_CONSTEXPR_SINCE_CXX20 void partial_sort(
    _RandomAccessIterator __first, _RandomAccessIterator __middle, _RandomAccessIterator __last, _Compare __comp) {
  static_assert(std::is_copy_constructible<_RandomAccessIterator>::value, "Iterators must be copy constructible.");
  static_assert(std::is_copy_assignable<_RandomAccessIterator>::value, "Iterators must be copy assignable.");

  (void)std::__partial_sort<_ClassicAlgPolicy>(std::move(__first), std::move(__middle), std::move(__last), __comp);
}

template <class _RandomAccessIterator>
inline _LIBCPP_CONSTEXPR_SINCE_CXX20 void
partial_sort(_RandomAccessIterator __first, _RandomAccessIterator __middle, _RandomAccessIterator __last) {
  std::partial_sort(__first, __middle, __last, __less<>());
}

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___ALGORITHM_PARTIAL_SORT_H
