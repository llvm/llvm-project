//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___PSTL_BACKEND_FWD_H
#define _LIBCPP___PSTL_BACKEND_FWD_H

#include <__config>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

//
// This header declares available PSTL backends and the functions that must be implemented in order for the
// PSTL algorithms to be provided.
//
// Backends often do not implement the full set of functions themselves -- a configuration of the PSTL is
// usually a set of backends "stacked" together which each implement some algorithms under some execution
// policies. It is only necessary for the "stack" of backends to implement all algorithms under all execution
// policies, but a single backend is not required to implement everything on its own.
//
// The signatures used by each backend function are documented below.
//
// Exception handling
// ==================
//
// PSTL backends are expected to report errors (i.e. failure to allocate) by returning a disengaged `optional` from
// their implementation. Exceptions shouldn't be used to report an internal failure-to-allocate, since all exceptions
// are turned into a program termination at the front-end level. When a backend returns a disengaged `optional` to the
// frontend, the frontend will turn that into a call to `std::__throw_bad_alloc();` to report the internal failure to
// the user.
//
// Backends
// ========
//
// There are currently 3 different backends:
// - `composition` ("one-liners") backend (`backends/composition.h`).
//   It only reframes the calls in terms of other more general functions, e.g. `std::generate(std::execution::par, ...)`
//   is reframed in terms of `std::for_each(std::execution::par, ...)`.
// - `serial` backend (`backends/serial.h`).
//   This backend only delegates the calls to the serial implementations of the algorithms. For example,
//   `std::set_symmetric_difference(std::execution::par, ...)` will be forwarded to
//   `std::set_symmetric_difference(...)`.
// - `statpart` backend (`backends/statpart.h`).
//   This backend provides real parallel implementations of the algorithms and uses an underlying parallelism provider
//   to run them. While implementations in this backend vary a lot depending on the nature of the algorithm, they share
//   a common approach of statically partitioning the input range up front.
//
// Configurations
// ==============
//
// There are 2 backend configurations. Backends are listed in priority order: an algorithm is dispatched to the first
// backend in the list that implements it.
// - On platforms with support for threading:
//   `statpart`, `composition`, `serial`.
// - Otherwise, when threading is not available:
//   `serial`, `composition`.

#if _LIBCPP_STD_VER >= 17

_LIBCPP_BEGIN_NAMESPACE_STD
namespace __pstl {

template <class... _Backends>
struct __backend_configuration;

struct __composition_backend_tag;
struct __serial_backend_tag;
struct __statpart_backend_tag;

#  if _LIBCPP_HAS_THREADS
using __current_configuration _LIBCPP_NODEBUG =
    __backend_configuration<__statpart_backend_tag, __composition_backend_tag, __serial_backend_tag>;
#  else // ...New vendors can add parallel backends here...
using __current_configuration _LIBCPP_NODEBUG =
    __backend_configuration<__serial_backend_tag, __composition_backend_tag>;
#  endif

template <class _Backend, class _ExecutionPolicy>
struct __adjacent_difference;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryOperation>
// optional<_ForwardIterator2>
// operator()(_Policy&& __policy, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                _ForwardIterator2 __first2, _BinaryOperation &&__op) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __adjacent_find;
// template <class _Policy, class _ForwardIterator, class _BinaryPredicate>
// optional<_ForwardIterator>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last,
//                                _BinaryPredicate __predicate) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __all_of;
// template <class _Policy, class _ForwardIterator, class _Predicate>
// optional<bool>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __any_of;
// template <class _Policy, class _ForwardIterator, class _Predicate>
// optional<bool>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __copy;
// template <class _Policy, class _ForwardIterator, class _ForwardOutIterator>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _ForwardOutIterator __out_it) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __copy_if;
// template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Predicate>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _ForwardOutIterator __out_it, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __copy_n;
// template <class _Policy, class _ForwardIterator, class _Size, class _ForwardOutIterator>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator __first, _Size __n, _ForwardOutIterator __out_it) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __count;
// template <class _Policy, class _ForwardIterator, class _Tp>
// optional<__iter_diff_t<_ForwardIterator>>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Tp const& __value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __count_if;
// template <class _Policy, class _ForwardIterator, class _Predicate>
// optional<__iter_diff_t<_ForwardIterator>>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __destroy;
// template <class _Policy, class _ForwardIterator>
// optional<__empty>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __destroy_n;
// template <class _Policy, class _ForwardIterator, class _Size>
// optional<_ForwardIterator>
// operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __equal;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Predicate>
// optional<bool>
// operator()(_Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                       _ForwardIterator2 __first2, _ForwardIterator2 __last2,
//                       _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __equal_3leg;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Predicate>
// optional<bool>
// operator()(_Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                       _ForwardIterator2 __first2,
//                       _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __fill;
// template <class _Policy, class _ForwardIterator, class _Tp>
// optional<__empty>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Tp const& __value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __fill_n;
// template <class _Policy, class _ForwardIterator, class _Size, class _Tp>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _Size __n, _Tp const& __value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __find;
// template <class _Policy, class _ForwardIterator, class _Tp>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, const _Tp& __value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __find_end;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Predicate>
// optional<_ForwardIterator1>
// operator()(_Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                       _ForwardIterator2 __first2, _ForwardIterator2 __last2, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __find_first_of;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Predicate>
// optional<_ForwardIterator1>
// operator()(_Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                       _ForwardIterator2 __first2, _ForwardIterator2 __last2, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __find_if;
// template <class _Policy, class _ForwardIterator, class _Predicate>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __find_if_not;
// template <class _Policy, class _ForwardIterator, class _Predicate>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __for_each;
// template <class _Policy, class _ForwardIterator, class _Function>
// optional<__empty>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Function __func) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __for_each_n;
// template <class _Policy, class _ForwardIterator, class _Size, class _Function>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _Size __size, _Function __func) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __generate;
// template <class _Policy, class _ForwardIterator, class _Generator>
// optional<__empty>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Generator __gen) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __generate_n;
// template <class _Policy, class _ForwardIterator, class _Size, class _Generator>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _Size __n, _Generator __gen) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __includes;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Compare>
// optional<bool>
// operator()(_Policy&& __policy, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                _ForwardIterator2 __first2, _ForwardIterator2 __last2,
//                                _Compare __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __inclusive_scan;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2,
//                          class _BinaryOperation>
// optional<_ForwardIterator2>
// operator()(_Policy&&, _ForwardIterator1 __first, _ForwardIterator1 __last,
//                       _ForwardIterator2 __result,
//                       _BinaryOperation __reduce) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __inclusive_scan_init;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2,
//                          class _BinaryOperation, class _Tp>
// optional<_ForwardIterator2>
// operator()(_Policy&&, _ForwardIterator1 __first, _ForwardIterator1 __last,
//                       _ForwardIterator2 __result,
//                       _BinaryOperation __reduce,
//                       _Tp __value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __inplace_merge;
// template <class _Policy, class _BidirectionalIterator, class _Compare>
// optional<__empty>
// operator()(_Policy&&, _BidirectionalIterator __first,
//                       _BidirectionalIterator __middle,
//                       _BidirectionalIterator __last,
//                       _Compare __compare) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __is_heap;
// template <class _Policy, class _RandomAccessIterator, class _Comp>
// optional<bool>
// operator()(_Policy&& __policy, _RandomAccessIterator __first, _RandomAccessIterator __last,
//                                _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __is_heap_until;
// template <class _Policy, class _RandomAccessIterator, class _Comp>
// optional<_RandomAccessIterator>
// operator()(_Policy&& __policy, _RandomAccessIterator __first, _RandomAccessIterator __last,
//                                _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __is_partitioned;
// template <class _Policy, class _ForwardIterator, class _Predicate>
// optional<bool>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __is_sorted;
// template <class _Policy, class _ForwardIterator, class _Comp>
// optional<bool>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Comp&& __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __is_sorted_until;
// template <class _Policy, class _ForwardIterator, class _Comp>
// optional<_ForwardIterator>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Comp&& __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __lexicographical_compare;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Comp>
// optional<bool>
// operator()(_Policy&& __policy, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                _ForwardIterator2 __first2, _ForwardIterator2 __last2, _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __max_element;
// template <class _Policy, class _ForwardIterator, class _Compare>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Compare __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __merge;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Comp>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                       _ForwardIterator2 __first2, _ForwardIterator2 __last2,
//                       _ForwardOutIterator __result, _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __min_element;
// template <class _Policy, class _ForwardIterator, class _Compare>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Compare __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __minmax_element;
// template <class _Policy, class _ForwardIterator, class _Compare>
// optional<pair<_ForwardIterator, _ForwardIterator>>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Compare __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __mismatch;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Comp>
// optional<pair<_ForwardIterator1, _ForwardIterator2>>
// operator()(_Policy&& __policy, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                _ForwardIterator2 __first2, _ForwardIterator2 __last2,
//                                _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __mismatch_3leg;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Comp>
// optional<pair<_ForwardIterator1, _ForwardIterator2>>
// operator()(_Policy&& __policy, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                _ForwardIterator2 __first2, _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __move;
// template <class _Policy, class _ForwardIterator, class _ForwardOutIterator>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _ForwardOutIterator __out_it) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __none_of;
// template <class _Policy, class _ForwardIterator, class _Predicate>
// optional<bool>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __nth_element;
// template <class _Policy, class _RandomAccessIterator, class _Comp>
// optional<__empty>
// operator()(_Policy&&, _RandomAccessIterator __first,
//                       _RandomAccessIterator __nth,
//                       _RandomAccessIterator __last,
//                       _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __partial_sort;
// template <class _Policy, class _RandomAccessIterator, class _Comp>
// optional<__empty>
// operator()(_Policy&&, _RandomAccessIterator __first, _RandomAccessIterator __middle,
//                       _RandomAccessIterator __last, _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __partial_sort_copy;
// template <class _Policy, class _ForwardIterator, class _RandomAccessIterator, class _Comp>
// optional<_RandomAccessIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _RandomAccessIterator __result_first, _RandomAccessIterator __result_last,
//                       _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __partition;
// template <class _Policy, class _ForwardIterator, class _Predicate>
// optional<_ForwardIterator>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __partition_copy;
// template <class _Policy, class _ForwardIterator,
//           class _ForwardOutIterator1, class _ForwardOutIterator2, class _Predicate>
// optional<pair<_ForwardOutIterator1, _ForwardOutIterator2>>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last,
//                                _ForwardOutIterator1 __out_true, _ForwardOutIterator2 __out_false,
//                                _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __reduce;
// template <class _Policy, class _ForwardIterator, class _Tp, class _BinaryOperation>
// optional<_Tp>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _Tp __init, _BinaryOperation __op) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __remove;
// template <class _Policy, class _ForwardIterator, class _Tp>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, const _Tp& __value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __remove_copy;
// template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Tp>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _ForwardOutIterator __out_it,
//                       const _Tp &__value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __remove_copy_if;
// template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Predicate>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _ForwardOutIterator __out_it,
//                       _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __remove_if;
// template <class _Policy, class _ForwardIterator, class _Predicate>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __replace;
// template <class _Policy, class _ForwardIterator, class _Tp>
// optional<__empty>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _Tp const& __old, _Tp const& __new) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __replace_copy;
// template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Tp>
// optional<__empty>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _ForwardOutIterator __out_it,
//                       _Tp const& __old_value,
//                       _Tp const& __new_value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __replace_copy_if;
// template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Predicate, class _Tp>
// optional<__empty>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _ForwardOutIterator __out_it,
//                       _Predicate __pred,
//                       _Tp const& __new_value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __replace_if;
// template <class _Policy, class _ForwardIterator, class _Predicate, class _Tp>
// optional<__empty>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _Predicate __pred, _Tp const& __new_value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __reverse;
// template <class _Policy, class _BidirectionalIterator>
// optional<__empty>
// operator()(_Policy&&, _BidirectionalIterator __first, _BidirectionalIterator __last) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __reverse_copy;
// template <class _Policy, class _BidirectionalIterator, class _ForwardIterator>
// optional<_ForwardIterator>
// operator()(_Policy&&, _BidirectionalIterator __first, _BidirectionalIterator __last,
//                       _ForwardIterator __result) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __rotate;
// template <class _Policy, class _ForwardIterator>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __middle, _ForwardIterator __last) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __rotate_copy;
// template <class _Policy, class _ForwardIterator, class _ForwardOutIterator>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __middle, _ForwardIterator __last,
//                       _ForwardOutIterator __out_it) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __search;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryPredicate>
// optional<_ForwardIterator1>
// operator()(_Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                       _ForwardIterator2 __first2, _ForwardIterator2 __last2, _BinaryPredicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __search_n;
// template <class _Policy, class _ForwardIterator, class _Size, class _T, class _Predicate>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _Size __count, const _T& __value, _Predicate __pred) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __set_difference;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Compare>
// optional<_ForwardOutIterator>
// operator()(_Policy&& __policy, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                _ForwardIterator2 __first2, _ForwardIterator2 __last2,
//                                _ForwardOutIterator __result,
//                                _Compare __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __set_intersection;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Compare>
// optional<_ForwardOutIterator>
// operator()(_Policy&& __policy, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                _ForwardIterator2 __first2, _ForwardIterator2 __last2,
//                                _ForwardOutIterator __result,
//                                _Compare __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __set_symmetric_difference;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Compare>
// optional<_ForwardOutIterator>
// operator()(_Policy&& __policy, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                _ForwardIterator2 __first2, _ForwardIterator2 __last2,
//                                _ForwardOutIterator __result,
//                                _Compare __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __set_union;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _ForwardOutIterator, class _Compare>
// optional<_ForwardOutIterator>
// operator()(_Policy&& __policy, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                _ForwardIterator2 __first2, _ForwardIterator2 __last2,
//                                _ForwardOutIterator __result,
//                                _Compare __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __shift_left;
// template <class _Policy, class _ForwardIterator, class _Distance>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Distance __n) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __shift_right;
// template <class _Policy, class _ForwardIterator, class _Distance>
// optional<_ForwardIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last, _Distance __n) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __sort;
// template <class _Policy, class _RandomAccessIterator, class _Comp>
// optional<__empty>
// operator()(_Policy&&, _RandomAccessIterator __first, _RandomAccessIterator __last, _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __stable_partition;
// template <class _Policy, class _BidirectionalIterator, class _Predicate>
// optional<_BidirectionalIterator>
// operator()(_Policy&& __policy, _BidirectionalIterator __first, _BidirectionalIterator __last, _Predicate __pred)
// const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __stable_sort;
// template <class _Policy, class _RandomAccessIterator, class _Comp>
// optional<__empty>
// operator()(_Policy&&, _RandomAccessIterator __first, _RandomAccessIterator __last, _Comp __comp) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __swap_ranges;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2>
// optional<_ForwardIterator2>
// operator()(_Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                       _ForwardIterator2 __first2) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __transform;
// template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _UnaryOperation>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _ForwardOutIterator __result,
//                       _UnaryOperation __op) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __transform_binary;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2,
//                          class _ForwardOutIterator,
//                          class _BinaryOperation>
// optional<_ForwardOutIterator>
// operator()(_Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                       _ForwardIterator2 __first2,
//                       _ForwardOutIterator __result,
//                       _BinaryOperation __op) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __transform_exclusive_scan;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2,
//                          class _Tp, class _BinaryOperation, class _UnaryOperation>
// optional<_ForwardIterator2>
// operator()(_Policy&&, _ForwardIterator1 __first, _ForwardIterator1 __last,
//                       _ForwardIterator2 __result,
//                       _Tp __init,
//                       _BinaryOperation __reduce,
//                       _UnaryOperation __transform) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __transform_inclusive_scan;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2,
//                          class _BinaryOperation, class _UnaryOperation>
// optional<_ForwardIterator2>
// operator()(_Policy&&, _ForwardIterator1 __first, _ForwardIterator1 __last,
//                       _ForwardIterator2 __result,
//                       _BinaryOperation __reduce,
//                       _UnaryOperation __transform) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __transform_inclusive_scan_init;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2,
//                          class _BinaryOperation, class _UnaryOperation, class _Tp>
// optional<_ForwardIterator2>
// operator()(_Policy&&, _ForwardIterator1 __first, _ForwardIterator1 __last,
//                       _ForwardIterator2 __result,
//                       _BinaryOperation __reduce,
//                       _UnaryOperation __transform,
//                       _Tp __init) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __transform_reduce;
// template <class _Policy, class _ForwardIterator, class _Tp, class _BinaryOperation, class _UnaryOperation>
// optional<_Tp>
// operator()(_Policy&&, _ForwardIterator __first, _ForwardIterator __last,
//                       _Tp __init,
//                       _BinaryOperation __reduce,
//                       _UnaryOperation __transform) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __transform_reduce_binary;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2,
//           class _Tp, class _BinaryOperation1, class _BinaryOperation2>
// optional<_Tp> operator()(_Policy&&, _ForwardIterator1 __first1, _ForwardIterator1 __last1,
//                                     _ForwardIterator2 __first2,
//                                     _Tp __init,
//                                     _BinaryOperation1 __reduce,
//                                     _BinaryOperation2 __transform) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_copy;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2>
// optional<_ForwardIterator2>
// operator()(_Policy&& __policy, _ForwardIterator1 __first, _ForwardIterator1 __last, _ForwardIterator2 __result) const
// noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_copy_n;
// template <class _Policy, class _ForwardIterator1, class _Size, class _ForwardIterator2>
// optional<_ForwardIterator2>
// operator()(_Policy&& __policy, _ForwardIterator1 __first, _Size __n, _ForwardIterator2 __result) const
// noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_default_construct;
// template <class _Policy, class _ForwardIterator>
// optional<__empty>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_default_construct_n;
// template <class _Policy, class _ForwardIterator, class _Size>
// optional<_ForwardIterator>
// operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_fill;
// template <class _Policy, class _ForwardIterator, class _Tp>
// optional<__empty>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, const _Tp &__value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_fill_n;
// template <class _Policy, class _ForwardIterator, class _Size, class _Tp>
// optional<_ForwardIterator>
// operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n, const _Tp &__value) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_move;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2>
// optional<_ForwardIterator2>
// operator()(_Policy&& __policy, _ForwardIterator1 __first, _ForwardIterator1 __last, _ForwardIterator2 __result) const
// noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_move_n;
// template <class _Policy, class _ForwardIterator1, class _Size, class _ForwardIterator2>
// optional<pair<_ForwardIterator1, _ForwardIterator2>>
// operator()(_Policy&& __policy, _ForwardIterator1 __first, _Size __n, _ForwardIterator2 __result) const
// noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_value_construct;
// template <class _Policy, class _ForwardIterator>
// optional<__empty>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __uninitialized_value_construct_n;
// template <class _Policy, class _ForwardIterator, class _Size>
// optional<_ForwardIterator>
// operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __unique;
// template <class _Policy, class _ForwardIterator, class _BinaryPredicate>
// optional<_ForwardIterator>
// operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last,
//                                _BinaryPredicate __predicate) const noexcept;

template <class _Backend, class _ExecutionPolicy>
struct __unique_copy;
// template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryPredicate>
// optional<_ForwardIterator2>
// operator()(_Policy&& __policy, _ForwardIterator1 __first, _ForwardIterator1 __last,
//                                _ForwardIterator2 __result, _BinaryPredicate __predicate) const noexcept;

} // namespace __pstl
_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___PSTL_BACKEND_FWD_H
