//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___PSTL_BACKENDS_COMPOSITION_H
#define _LIBCPP___PSTL_BACKENDS_COMPOSITION_H

#include <__algorithm/adjacent_find.h>
#include <__algorithm/copy_n.h>
#include <__algorithm/equal.h>
#include <__algorithm/fill_n.h>
#include <__algorithm/find.h>
#include <__algorithm/find_if.h>
#include <__algorithm/for_each_n.h>
#include <__algorithm/is_sorted.h>
#include <__algorithm/mismatch.h>
#include <__config>
#include <__functional/identity.h>
#include <__functional/not_fn.h>
#include <__functional/operations.h>
#include <__iterator/concepts.h>
#include <__iterator/iterator_traits.h>
#include <__iterator/next.h>
#include <__iterator/prev.h>
#include <__iterator/reverse_iterator.h>
#include <__memory/addressof.h>
#include <__memory/construct_at.h>
#include <__memory/uninitialized_algorithms.h>
#include <__optional/comparison.h>
#include <__optional/nullopt_t.h>
#include <__optional/optional.h>
#include <__pstl/backend_fwd.h>
#include <__pstl/dispatch.h>
#include <__type_traits/desugars_to.h>
#include <__utility/empty.h>
#include <__utility/forward.h>
#include <__utility/move.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

#if _LIBCPP_STD_VER >= 17

_LIBCPP_BEGIN_NAMESPACE_STD
namespace __pstl {

//
// This file provides an incomplete PSTL backend that implements all of the PSTL algorithms
// based on a smaller set of basis operations.
//
// It is intended as a building block for other PSTL backends that implement some operations more
// efficiently but may not want to define the full set of PSTL algorithms.
//
// This backend implements all the PSTL algorithms based on the following basis operations:
//
// find_end family
// ------------------
// No other algorithms based on find_end
//
// is_heap_until family
// --------------
// - is_heap
//
// find_if family
// --------------
// - find
// - find_if_not
// - any_of
// - all_of
// - none_of
// - is_partitioned
// - find_first_of
//
// min_element family
// ---------------
// - max_element
//
// minmax_element family
// -------------------
// No other algorithms based on minmax_element
//
// mismatch family
// ---------------
// - adjacent_find
// - is_sorted
// - is_sorted_until
// - lexicographical_compare
// - mismatch_3leg
//
// for_each family
// ---------------
// - destroy
// - destroy_n
// - for_each_n
// - fill
// - fill_n
// - replace
// - replace_if
// - generate
// - generate_n
// - uninitialized_default_construct
// - uninitialized_default_construct_n
// - uninitialized_value_construct
// - uninitialized_value_construct_n
// - uninitialized_fill
// - uninitialized_fill_n
//
// merge family
// ------------
// No other algorithms based on merge
//
// reverse family
// ------------
// No other algorithms based on reverse
//
// search family
// ------------
// No other algorithms based on search
//
// search_n family
// ------------------
// No other algorithms based on search_n
//
// stable_sort family
// ------------------
// - sort
//
// swap_ranges family
// ------------
// No other algorithms based on swap_ranges
//
// transform_reduce and transform_reduce_binary family
// ---------------------------------------------------
// - count_if
// - count
// - equal(3 legs)
// - equal
// - reduce
//
// transform and transform_binary family
// -------------------------------------
// - adjacent_difference
// - copy
// - copy_n
// - move
// - replace_copy
// - replace_copy_if
// - reverse_copy
// - rotate_copy
//
// uninitialized_copy family
// -------------------------------------
// - uninitialized_copy_n
//
// uninitialized_move family
// -------------------------------------
// - uninitialized_move_n
//
// transform_inclusive_scan_init family
// -------------------------------------
// - __inclusive_scan
// - __inclusive_scan_init
// - __transform_inclusive_scan
//
// copy_if family
// --------------
// - remove_copy
// - remove_copy_if
//
// remove_if family
// ----------------
// - remove
//

//////////////////////////////////////////////////////////////
// find_if family
//////////////////////////////////////////////////////////////
template <class _ExecutionPolicy>
struct __find<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Tp>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, const _Tp& __value) const noexcept {
    using _FindIf = __dispatch<__find_if, __current_configuration, _ExecutionPolicy>;
    return _FindIf()(
        __policy, std::move(__first), std::move(__last), [&](__iterator_reference<_ForwardIterator> __element) {
          return __element == __value;
        });
  }
};

template <class _ExecutionPolicy>
struct __find_if_not<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Pred>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Pred&& __pred) const noexcept {
    using _FindIf = __dispatch<__find_if, __current_configuration, _ExecutionPolicy>;
    return _FindIf()(__policy, __first, __last, std::not_fn(std::forward<_Pred>(__pred)));
  }
};

template <class _ExecutionPolicy>
struct __any_of<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Pred>
  [[nodiscard]] optional<bool>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Pred&& __pred) const noexcept {
    using _FindIf = __dispatch<__find_if, __current_configuration, _ExecutionPolicy>;
    auto __res    = _FindIf()(__policy, __first, __last, std::forward<_Pred>(__pred));
    if (!__res)
      return nullopt;
    return *__res != __last;
  }
};

template <class _ExecutionPolicy>
struct __all_of<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Pred>
  [[nodiscard]] optional<bool>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Pred&& __pred) const noexcept {
    using _AnyOf = __dispatch<__any_of, __current_configuration, _ExecutionPolicy>;
    auto __res   = _AnyOf()(__policy, __first, __last, [&](__iterator_reference<_ForwardIterator> __value) {
      return !__pred(__value);
    });
    if (!__res)
      return nullopt;
    return !*__res;
  }
};

template <class _ExecutionPolicy>
struct __none_of<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Pred>
  [[nodiscard]] optional<bool>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Pred&& __pred) const noexcept {
    using _AnyOf = __dispatch<__any_of, __current_configuration, _ExecutionPolicy>;
    auto __res   = _AnyOf()(__policy, __first, __last, std::forward<_Pred>(__pred));
    if (!__res)
      return nullopt;
    return !*__res;
  }
};

template <class _ExecutionPolicy>
struct __is_partitioned<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Pred>
  [[nodiscard]] optional<bool>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Pred&& __pred) const noexcept {
    using _FindIfNot   = __dispatch<__find_if_not, __current_configuration, _ExecutionPolicy>;
    auto __maybe_first = _FindIfNot()(__policy, std::move(__first), __last, __pred);
    if (__maybe_first == nullopt)
      return nullopt;

    __first = *__maybe_first;
    if (__first == __last)
      return true;
    ++__first;
    using _NoneOf = __dispatch<__none_of, __current_configuration, _ExecutionPolicy>;
    return _NoneOf()(__policy, std::move(__first), std::move(__last), __pred);
  }
};

template <class _ExecutionPolicy>
struct __find_first_of<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Predicate>
  [[nodiscard]] optional<_ForwardIterator1>
  operator()(_Policy&& __policy,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _ForwardIterator2 __last2,
             _Predicate&& __pred) const noexcept {
    using _FindIf = __dispatch<__find_if, __current_configuration, _ExecutionPolicy>;
    using _Ref1   = __iterator_reference<_ForwardIterator1>;
    using _Ref2   = __iterator_reference<_ForwardIterator2>;
    return _FindIf()(__policy, std::move(__first1), std::move(__last1), [&](_Ref1 __element) {
      if constexpr (__desugars_to_v<__equal_tag, _Predicate, _Ref1, _Ref2>) {
        // bypass an equality predicate and call directly to std::find() to allow more vectorization
        return std::find(__first2, __last2, __element) != __last2;
      } else {
        return std::find_if(__first2, __last2, [&](_Ref2 __value) { return __pred(__element, __value); }) != __last2;
      }
    });
  }
};

//////////////////////////////////////////////////////////////
// min_element family
//////////////////////////////////////////////////////////////

template <class _ExecutionPolicy>
struct __max_element<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Compare>
  optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Compare __comp) const noexcept {
    using _MinElement = __dispatch<__min_element, __current_configuration, _ExecutionPolicy>;
    using _Ref        = __iterator_reference<_ForwardIterator>;
    // Express max_element via min_element by replacing the comparison
    // "lhs OP rhs" with "rhs OP lhs".
    return _MinElement()(
        __policy, std::move(__first), std::move(__last), [__comp = std::move(__comp)](_Ref __lhs, _Ref __rhs) {
          return __comp(__rhs, __lhs);
        });
  }
};

//////////////////////////////////////////////////////////////
// mismatch family
//////////////////////////////////////////////////////////////

template <class _ExecutionPolicy>
struct __lexicographical_compare<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Comp>
  [[nodiscard]] optional<bool>
  operator()(_Policy&& __policy,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _ForwardIterator2 __last2,
             _Comp __comp) const noexcept {
    using _Mismatch = __dispatch<__mismatch, __current_configuration, _ExecutionPolicy>;
    using _Ref1     = __iterator_reference<_ForwardIterator1>;
    using _Ref2     = __iterator_reference<_ForwardIterator2>;
    // find the first pair of elements that are not equal, or the end of one or both of the ranges
    auto __res = _Mismatch()(__policy, __first1, __last1, __first2, __last2, [&](_Ref1 __lhs, _Ref2 __rhs) {
      return !__comp(__lhs, __rhs) && !__comp(__rhs, __lhs); // derive equality from the less-than predicate
    });
    if (!__res) // if the underlying mismatch operation failed, return nullopt
      return nullopt;
    if (__res->first == __last1)       // the first range is exhausted,
      return __res->second != __last2; // it is lexicographically less if the second range is not exhausted.
    if (__res->second == __last2)      // the second range is exhausted,
      return false;                    // the first range is not exhausted, so it is not lexicographically less.
    return __comp(*__res->first, *__res->second); // otherwise, compare the first pair of non-equal elements
  }
};

template <class _ExecutionPolicy>
struct __mismatch_3leg<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Comp>
  optional<pair<_ForwardIterator1, _ForwardIterator2>>
  operator()(_Policy&& __policy,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _Comp __comp) const noexcept {
    if constexpr (__has_random_access_iterator_category_or_concept<_ForwardIterator1>::value &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator2>::value) {
      // Forward to the 4-legged version of mismatch.
      using _Mismatch           = __dispatch<__mismatch, __current_configuration, _ExecutionPolicy>;
      _ForwardIterator2 __last2 = __first2 + (__last1 - __first1);
      return _Mismatch()(
          __policy,
          std::move(__first1),
          std::move(__last1),
          std::move(__first2),
          std::move(__last2),
          std::move(__comp));
    } else {
      // Currently only random access iterators are supported for parallel mismatch_3leg.
      return std::mismatch(std::move(__first1), std::move(__last1), std::move(__first2), std::move(__comp));
    }
  }
};

template <class _ExecutionPolicy>
struct __adjacent_find<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _BinaryPredicate>
  optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _BinaryPredicate __predicate)
      const noexcept {
    if constexpr (__has_bidirectional_iterator_category<_ForwardIterator>::value) {
      using _Mismatch = __dispatch<__mismatch, __current_configuration, _ExecutionPolicy>;
      if (__first == __last) {
        return __last; // Empty range, return __last.
      }
      _ForwardIterator __first2 = std::next(__first);
      if (__first2 == __last) {
        return __last; // Single element range, no adjacent elements, return __last.
      }
      _ForwardIterator __last2 = std::prev(__last);
      // Find the first match within two overlapping ranges, expressed as a double negation of the predicate:
      //   [first, __last - 1)
      //   [first + 1, __last)
      auto __res = _Mismatch()(
          __policy,
          std::move(__first),
          std::move(__last2),
          std::move(__first2),
          __last,
          [&](__iterator_reference<_ForwardIterator> __lhs, __iterator_reference<_ForwardIterator> __rhs) {
            return !__predicate(__lhs, __rhs);
          });
      if (!__res) {
        return nullopt; // Failed to run the algorithm, propagate the error.
      }
      if (__res->second == __last) {
        return __last; // No adjacent elements found, return __last.
      }
      return __res->first; // Return the first iterator of the pair of mismatched elements.
    } else {
      // Currently anything outside bidirectional iterators has to be processed serially
      return std::adjacent_find(std::move(__first), std::move(__last), std::move(__predicate));
    }
  }
};

template <class _ExecutionPolicy>
struct __is_heap<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _RandomAccessIterator, class _Comp>
  [[nodiscard]] optional<bool> operator()(
      _Policy&& __policy, _RandomAccessIterator __first, _RandomAccessIterator __last, _Comp&& __comp) const noexcept {
    using _IsHeapUntil = __dispatch<__is_heap_until, __current_configuration, _ExecutionPolicy>;
    auto __res         = _IsHeapUntil()(__policy, std::move(__first), __last, std::forward<_Comp>(__comp));
    if (!__res) {
      return nullopt; // Failed to run the algorithm, propagate the error.
    }
    return *__res == __last; // is_heap_until returns the last iterator when no heap violations are found in the range.
  }
};

template <class _ExecutionPolicy>
struct __is_sorted_until<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Comp>
  optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Comp&& __comp) const noexcept {
    using _AdjacentFind = __dispatch<__adjacent_find, __current_configuration, _ExecutionPolicy>;
    using _Ref          = __iterator_reference<_ForwardIterator>;
    // Find the first pair of adjacent elements that are not in sorted order (i.e. __comp(__rhs, __lhs) is true).
    auto __res = _AdjacentFind()(__policy, std::move(__first), __last, [&](_Ref __lhs, _Ref __rhs) {
      return __comp(__rhs, __lhs);
    });
    if (!__res) {
      return nullopt; // Failed to run the algorithm, propagate the error.
    }
    if (*__res == __last) {
      return __last; // Range is sorted, return __last.
    }
    ++*__res; // Advance the iterator to the first unsorted element.
    return *__res;
  }
};

template <class _ExecutionPolicy>
struct __is_sorted<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Comp>
  [[nodiscard]] optional<bool>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Comp&& __comp) const noexcept {
    using _IsSortedUntil = __dispatch<__is_sorted_until, __current_configuration, _ExecutionPolicy>;
    auto __res           = _IsSortedUntil()(__policy, std::move(__first), __last, std::forward<_Comp>(__comp));
    if (!__res) {
      return nullopt; // Failed to run the algorithm, propagate the error.
    }
    return *__res == __last; // If the first unsorted element is the end of the range, the range is sorted.
  }
};

//////////////////////////////////////////////////////////////
// for_each family
//////////////////////////////////////////////////////////////

template <class _ExecutionPolicy>
struct __destroy<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator>
  optional<__empty> operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last) const noexcept {
    using _ForEach = __dispatch<__for_each, __current_configuration, _ExecutionPolicy>;
    using _Ref     = __iterator_reference<_ForwardIterator>;
    return _ForEach()(__policy, std::move(__first), std::move(__last), [&](_Ref __element) {
      std::destroy_at(std::addressof(__element));
    });
  }
};

template <class _ExecutionPolicy>
struct __destroy_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Size>
  optional<_ForwardIterator> operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n) const noexcept {
    using _ForEachN = __dispatch<__for_each_n, __current_configuration, _ExecutionPolicy>;
    using _Ref      = __iterator_reference<_ForwardIterator>;
    return _ForEachN()(__policy, std::move(__first), __n, [&](_Ref __element) {
      std::destroy_at(std::addressof(__element));
    });
  }
};

template <class _ExecutionPolicy>
struct __for_each_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Size, class _Function>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _Size __size, _Function __func) const noexcept {
    if constexpr (__has_random_access_iterator_category_or_concept<_ForwardIterator>::value) {
      using _ForEach          = __dispatch<__for_each, __current_configuration, _ExecutionPolicy>;
      _ForwardIterator __last = __first + __size;
      auto __res              = _ForEach()(__policy, std::move(__first), __last, std::move(__func));
      if (!__res) {
        return nullopt; // Failed to run the algorithm, propagate the error.
      }
      return __last;
    } else {
      // Otherwise, use the serial algorithm to avoid doing two passes over the input
      return std::for_each_n(std::move(__first), __size, std::move(__func));
    }
  }
};

template <class _ExecutionPolicy>
struct __fill<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Tp>
  [[nodiscard]] optional<__empty>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Tp const& __value) const noexcept {
    using _ForEach = __dispatch<__for_each, __current_configuration, _ExecutionPolicy>;
    using _Ref     = __iterator_reference<_ForwardIterator>;
    return _ForEach()(__policy, std::move(__first), std::move(__last), [&](_Ref __element) { __element = __value; });
  }
};

template <class _ExecutionPolicy>
struct __fill_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Size, class _Tp>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n, _Tp const& __value) const noexcept {
    if constexpr (__has_random_access_iterator_category_or_concept<_ForwardIterator>::value) {
      using _ForEachN = __dispatch<__for_each_n, __current_configuration, _ExecutionPolicy>;
      using _Ref      = __iterator_reference<_ForwardIterator>;
      return _ForEachN()(__policy, std::move(__first), __n, [&](_Ref __element) { __element = __value; });
    } else {
      // Otherwise, use the serial algorithm to avoid doing two passes over the input
      return std::fill_n(std::move(__first), __n, __value);
    }
  }
};

template <class _ExecutionPolicy>
struct __replace<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Tp>
  [[nodiscard]] optional<__empty>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Tp const& __old, _Tp const& __new)
      const noexcept {
    using _ReplaceIf = __dispatch<__replace_if, __current_configuration, _ExecutionPolicy>;
    using _Ref       = __iterator_reference<_ForwardIterator>;
    return _ReplaceIf()(
        __policy, std::move(__first), std::move(__last), [&](_Ref __element) { return __element == __old; }, __new);
  }
};

template <class _ExecutionPolicy>
struct __replace_if<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Pred, class _Tp>
  [[nodiscard]] optional<__empty> operator()(
      _Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Pred&& __pred, _Tp const& __new_value)
      const noexcept {
    using _ForEach = __dispatch<__for_each, __current_configuration, _ExecutionPolicy>;
    using _Ref     = __iterator_reference<_ForwardIterator>;
    return _ForEach()(__policy, std::move(__first), std::move(__last), [&](_Ref __element) {
      if (__pred(__element))
        __element = __new_value;
    });
  }
};

template <class _ExecutionPolicy>
struct __generate<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Generator>
  [[nodiscard]] optional<__empty>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Generator&& __gen) const noexcept {
    using _ForEach = __dispatch<__for_each, __current_configuration, _ExecutionPolicy>;
    using _Ref     = __iterator_reference<_ForwardIterator>;
    return _ForEach()(__policy, std::move(__first), std::move(__last), [&](_Ref __element) { __element = __gen(); });
  }
};

template <class _ExecutionPolicy>
struct __generate_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Size, class _Generator>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n, _Generator&& __gen) const noexcept {
    using _ForEachN = __dispatch<__for_each_n, __current_configuration, _ExecutionPolicy>;
    using _Ref      = __iterator_reference<_ForwardIterator>;
    return _ForEachN()(__policy, std::move(__first), __n, [&](_Ref __element) { __element = __gen(); });
  }
};

template <class _ExecutionPolicy>
struct __uninitialized_default_construct<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator>
  [[nodiscard]] optional<__empty>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last) const noexcept {
    using _ForEach   = __dispatch<__for_each, __current_configuration, _ExecutionPolicy>;
    using _ValueType = __iterator_value_type<_ForwardIterator>;
    using _Ref       = __iterator_reference<_ForwardIterator>;
    return _ForEach()(__policy, std::move(__first), std::move(__last), [](_Ref __element) {
      ::new (static_cast<void*>(std::addressof(__element))) _ValueType;
    });
  }
};

template <class _ExecutionPolicy>
struct __uninitialized_default_construct_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Size>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n) const noexcept {
    using _ForEachN  = __dispatch<__for_each_n, __current_configuration, _ExecutionPolicy>;
    using _ValueType = __iterator_value_type<_ForwardIterator>;
    using _Ref       = __iterator_reference<_ForwardIterator>;
    return _ForEachN()(__policy, std::move(__first), __n, [](_Ref __element) {
      ::new (static_cast<void*>(std::addressof(__element))) _ValueType;
    });
  }
};

template <class _ExecutionPolicy>
struct __uninitialized_value_construct<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator>
  [[nodiscard]] optional<__empty>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last) const noexcept {
    using _ForEach   = __dispatch<__for_each, __current_configuration, _ExecutionPolicy>;
    using _ValueType = __iterator_value_type<_ForwardIterator>;
    using _Ref       = __iterator_reference<_ForwardIterator>;
    return _ForEach()(__policy, std::move(__first), std::move(__last), [](_Ref __element) {
      ::new (static_cast<void*>(std::addressof(__element))) _ValueType();
    });
  }
};

template <class _ExecutionPolicy>
struct __uninitialized_value_construct_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Size>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n) const noexcept {
    using _ForEachN  = __dispatch<__for_each_n, __current_configuration, _ExecutionPolicy>;
    using _ValueType = __iterator_value_type<_ForwardIterator>;
    using _Ref       = __iterator_reference<_ForwardIterator>;
    return _ForEachN()(__policy, std::move(__first), __n, [](_Ref __element) {
      ::new (static_cast<void*>(std::addressof(__element))) _ValueType();
    });
  }
};

template <class _ExecutionPolicy>
struct __uninitialized_fill<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Tp>
  [[nodiscard]] optional<__empty>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, const _Tp& __value) const noexcept {
    using _ForEach   = __dispatch<__for_each, __current_configuration, _ExecutionPolicy>;
    using _ValueType = __iterator_value_type<_ForwardIterator>;
    using _Ref       = __iterator_reference<_ForwardIterator>;
    return _ForEach()(__policy, std::move(__first), std::move(__last), [&__value](_Ref __element) {
      ::new (static_cast<void*>(std::addressof(__element))) _ValueType(__value);
    });
  }
};

template <class _ExecutionPolicy>
struct __uninitialized_fill_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Size, class _Tp>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n, const _Tp& __value) const noexcept {
    using _ForEachN  = __dispatch<__for_each_n, __current_configuration, _ExecutionPolicy>;
    using _ValueType = __iterator_value_type<_ForwardIterator>;
    using _Ref       = __iterator_reference<_ForwardIterator>;
    return _ForEachN()(__policy, std::move(__first), __n, [&__value](_Ref __element) {
      ::new (static_cast<void*>(std::addressof(__element))) _ValueType(__value);
    });
  }
};

//////////////////////////////////////////////////////////////
// stable_sort family
//////////////////////////////////////////////////////////////
template <class _ExecutionPolicy>
struct __sort<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _RandomAccessIterator, class _Comp>
  optional<__empty> operator()(
      _Policy&& __policy, _RandomAccessIterator __first, _RandomAccessIterator __last, _Comp&& __comp) const noexcept {
    using _StableSort = __dispatch<__stable_sort, __current_configuration, _ExecutionPolicy>;
    return _StableSort()(__policy, std::move(__first), std::move(__last), std::forward<_Comp>(__comp));
  }
};

//////////////////////////////////////////////////////////////
// transform_reduce family
//////////////////////////////////////////////////////////////
template <class _ExecutionPolicy>
struct __count_if<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Predicate>
  [[nodiscard]] optional<__iterator_difference_type<_ForwardIterator>> operator()(
      _Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Predicate&& __pred) const noexcept {
    using _TransformReduce = __dispatch<__transform_reduce, __current_configuration, _ExecutionPolicy>;
    using _DiffT           = __iterator_difference_type<_ForwardIterator>;
    using _Ref             = __iterator_reference<_ForwardIterator>;
    return _TransformReduce()(
        __policy, std::move(__first), std::move(__last), _DiffT{}, std::plus{}, [&](_Ref __element) -> _DiffT {
          return __pred(__element) ? _DiffT(1) : _DiffT(0);
        });
  }
};

template <class _ExecutionPolicy>
struct __count<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Tp>
  [[nodiscard]] optional<__iterator_difference_type<_ForwardIterator>>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Tp const& __value) const noexcept {
    using _CountIf = __dispatch<__count_if, __current_configuration, _ExecutionPolicy>;
    using _Ref     = __iterator_reference<_ForwardIterator>;
    return _CountIf()(__policy, std::move(__first), std::move(__last), [&](_Ref __element) -> bool {
      return __element == __value;
    });
  }
};

template <class _ExecutionPolicy>
struct __equal_3leg<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Predicate>
  [[nodiscard]] optional<bool>
  operator()(_Policy&& __policy,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _Predicate&& __pred) const noexcept {
    using _TransformReduce = __dispatch<__transform_reduce_binary, __current_configuration, _ExecutionPolicy>;
    return _TransformReduce()(
        __policy,
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        true,
        std::logical_and{},
        std::forward<_Predicate>(__pred));
  }
};

template <class _ExecutionPolicy>
struct __equal<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Predicate>
  [[nodiscard]] optional<bool>
  operator()(_Policy&& __policy,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _ForwardIterator2 __last2,
             _Predicate&& __pred) const noexcept {
    if constexpr (__has_random_access_iterator_category<_ForwardIterator1>::value &&
                  __has_random_access_iterator_category<_ForwardIterator2>::value) {
      if (__last1 - __first1 != __last2 - __first2)
        return false;
      // Fall back to the 3 legged algorithm
      using _Equal3Leg = __dispatch<__equal_3leg, __current_configuration, _ExecutionPolicy>;
      return _Equal3Leg()(
          __policy, std::move(__first1), std::move(__last1), std::move(__first2), std::forward<_Predicate>(__pred));
    } else {
      // If we don't have random access, fall back to the serial algorithm cause we can't do much
      return std::equal(
          std::move(__first1),
          std::move(__last1),
          std::move(__first2),
          std::move(__last2),
          std::forward<_Predicate>(__pred));
    }
  }
};

template <class _ExecutionPolicy>
struct __reduce<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Tp, class _BinaryOperation>
  [[nodiscard]] optional<_Tp>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Tp __init, _BinaryOperation&& __op)
      const noexcept {
    using _TransformReduce = __dispatch<__transform_reduce, __current_configuration, _ExecutionPolicy>;
    return _TransformReduce()(
        __policy,
        std::move(__first),
        std::move(__last),
        std::move(__init),
        std::forward<_BinaryOperation>(__op),
        __identity{});
  }
};

//////////////////////////////////////////////////////////////
// transform family
//////////////////////////////////////////////////////////////
template <class _ExecutionPolicy>
struct __replace_copy_if<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Pred, class _Tp>
  [[nodiscard]] optional<__empty>
  operator()(_Policy&& __policy,
             _ForwardIterator __first,
             _ForwardIterator __last,
             _ForwardOutIterator __out_it,
             _Pred&& __pred,
             _Tp const& __new_value) const noexcept {
    using _Transform = __dispatch<__transform, __current_configuration, _ExecutionPolicy>;
    using _Ref       = __iterator_reference<_ForwardIterator>;
    auto __res =
        _Transform()(__policy, std::move(__first), std::move(__last), std::move(__out_it), [&](_Ref __element) {
          return __pred(__element) ? __new_value : __element;
        });
    if (__res == nullopt)
      return nullopt;
    return __empty{};
  }
};

template <class _ExecutionPolicy>
struct __replace_copy<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Tp>
  [[nodiscard]] optional<__empty>
  operator()(_Policy&& __policy,
             _ForwardIterator __first,
             _ForwardIterator __last,
             _ForwardOutIterator __out_it,
             _Tp const& __old_value,
             _Tp const& __new_value) const noexcept {
    using _ReplaceCopyIf = __dispatch<__replace_copy_if, __current_configuration, _ExecutionPolicy>;
    using _Ref           = __iterator_reference<_ForwardIterator>;
    return _ReplaceCopyIf()(
        __policy,
        std::move(__first),
        std::move(__last),
        std::move(__out_it),
        [&](_Ref __element) { return __element == __old_value; },
        __new_value);
  }
};

// TODO: Use the std::copy/move shenanigans to forward to std::memmove
//       Investigate whether we want to still forward to std::transform(policy)
//       in that case for the execution::par part, or whether we actually want
//       to run everything serially in that case.
template <class _ExecutionPolicy>
struct __move<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _ForwardOutIterator>
  [[nodiscard]] optional<_ForwardOutIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _ForwardOutIterator __out_it)
      const noexcept {
    using _Transform = __dispatch<__transform, __current_configuration, _ExecutionPolicy>;
    return _Transform()(__policy, std::move(__first), std::move(__last), std::move(__out_it), [&](auto&& __element) {
      return std::move(__element);
    });
  }
};

// TODO: Use the std::copy/move shenanigans to forward to std::memmove
template <class _ExecutionPolicy>
struct __copy<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _ForwardOutIterator>
  [[nodiscard]] optional<_ForwardOutIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _ForwardOutIterator __out_it)
      const noexcept {
    using _Transform = __dispatch<__transform, __current_configuration, _ExecutionPolicy>;
    return _Transform()(__policy, std::move(__first), std::move(__last), std::move(__out_it), __identity());
  }
};

template <class _ExecutionPolicy>
struct __copy_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Size, class _ForwardOutIterator>
  [[nodiscard]] optional<_ForwardOutIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _Size __n, _ForwardOutIterator __out_it) const noexcept {
    if constexpr (__has_random_access_iterator_category_or_concept<_ForwardIterator>::value) {
      using _Copy             = __dispatch<__copy, __current_configuration, _ExecutionPolicy>;
      _ForwardIterator __last = __first + __n;
      return _Copy()(__policy, std::move(__first), std::move(__last), std::move(__out_it));
    } else {
      // Otherwise, use the serial algorithm to avoid doing two passes over the input
      return std::copy_n(std::move(__first), __n, std::move(__out_it));
    }
  }
};

template <class _ExecutionPolicy>
struct __rotate_copy<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _ForwardOutIterator>
  [[nodiscard]] optional<_ForwardOutIterator>
  operator()(_Policy&& __policy,
             _ForwardIterator __first,
             _ForwardIterator __middle,
             _ForwardIterator __last,
             _ForwardOutIterator __out_it) const noexcept {
    using _Copy       = __dispatch<__copy, __current_configuration, _ExecutionPolicy>;
    auto __result_mid = _Copy()(__policy, __middle, std::move(__last), std::move(__out_it));
    if (__result_mid == nullopt)
      return nullopt;
    return _Copy()(__policy, std::move(__first), std::move(__middle), *std::move(__result_mid));
  }
};

template <class _ExecutionPolicy>
struct __reverse_copy<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _BidirectionalIterator, class _ForwardIterator>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy,
             _BidirectionalIterator __first,
             _BidirectionalIterator __last,
             _ForwardIterator __result) const noexcept {
    using _Copy = __dispatch<__copy, __current_configuration, _ExecutionPolicy>;
    return _Copy()(__policy,
                   std::reverse_iterator<_BidirectionalIterator>(std::move(__last)),
                   std::reverse_iterator<_BidirectionalIterator>(std::move(__first)),
                   std::move(__result));
  }
};

template <class _ExecutionPolicy>
struct __adjacent_difference<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryOperation>
  [[nodiscard]] optional<_ForwardIterator2>
  operator()(_Policy&& __policy,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __result,
             _BinaryOperation&& __op) const noexcept {
    using _TransformBinary = __dispatch<__transform_binary, __current_configuration, _ExecutionPolicy>;
    if (__first1 == __last1)
      return __result; // edge case: empty input range, just return the output iterator
    *__result = *__first1;
    ++__result;
    _ForwardIterator1 __first2 = std::next(__first1);
    if (__first2 == __last1)
      return __result; // edge case: not enough elements to perform adjacent difference, just return the output
                       // iterator
    // Process as a binary transform of two iterator ranges: [__first1 + 1, __last1) and [__first1, __last1 - 1)
    return _TransformBinary()(
        __policy,
        std::move(__first2),
        std::move(__last1),
        std::move(__first1),
        std::move(__result),
        std::forward<_BinaryOperation>(__op));
  }
};

//////////////////////////////////////////////////////////////
// uninitialized_copy family
//////////////////////////////////////////////////////////////

template <class _ExecutionPolicy>
struct __uninitialized_copy_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _Size, class _ForwardIterator2>
  optional<_ForwardIterator2>
  operator()(_Policy&& __policy, _ForwardIterator1 __first, _Size __n, _ForwardIterator2 __result) const noexcept {
    if constexpr (__has_random_access_iterator_category_or_concept<_ForwardIterator1>::value &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator2>::value) {
      using _UninitializedCopy = __dispatch<__uninitialized_copy, __current_configuration, _ExecutionPolicy>;
      _ForwardIterator1 __last = __first + __n;
      return _UninitializedCopy()(__policy, std::move(__first), std::move(__last), std::move(__result));
    } else {
      return std::uninitialized_copy_n(std::move(__first), __n, std::move(__result));
    }
  }
};

//////////////////////////////////////////////////////////////
// uninitialized_move family
//////////////////////////////////////////////////////////////

template <class _ExecutionPolicy>
struct __uninitialized_move_n<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _Size, class _ForwardIterator2>
  optional<pair<_ForwardIterator1, _ForwardIterator2>>
  operator()(_Policy&& __policy, _ForwardIterator1 __first, _Size __n, _ForwardIterator2 __result) const noexcept {
    if constexpr (__has_random_access_iterator_category_or_concept<_ForwardIterator1>::value &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator2>::value) {
      using _UninitializedMove = __dispatch<__uninitialized_move, __current_configuration, _ExecutionPolicy>;
      _ForwardIterator1 __last = __first + __n;
      auto __res               = _UninitializedMove()(__policy, std::move(__first), __last, std::move(__result));
      if (!__res)
        return nullopt; // Failed to run the parallel algorithm, propagate the failure
      return pair{__last, *__res};
    } else {
      return std::uninitialized_move_n(std::move(__first), __n, std::move(__result));
    }
  }
};

//////////////////////////////////////////////////////////////
// transform_inclusive_scan_init family
//////////////////////////////////////////////////////////////

template <class _ExecutionPolicy>
struct __inclusive_scan<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryOperation>
  [[nodiscard]] optional<_ForwardIterator2>
  operator()(_Policy&& __policy,
             _ForwardIterator1 __first,
             _ForwardIterator1 __last,
             _ForwardIterator2 __result,
             _BinaryOperation __reduce) const noexcept {
    using _TransformInclusiveScan = __dispatch<__transform_inclusive_scan, __current_configuration, _ExecutionPolicy>;
    return _TransformInclusiveScan()(
        __policy, std::move(__first), std::move(__last), std::move(__result), std::move(__reduce), __identity{});
  }
};

template <class _ExecutionPolicy>
struct __inclusive_scan_init<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryOperation, class _Tp>
  [[nodiscard]] optional<_ForwardIterator2>
  operator()(_Policy&& __policy,
             _ForwardIterator1 __first,
             _ForwardIterator1 __last,
             _ForwardIterator2 __result,
             _BinaryOperation __reduce,
             _Tp __init) const noexcept {
    using _TransformInclusiveScanInit =
        __dispatch<__transform_inclusive_scan_init, __current_configuration, _ExecutionPolicy>;
    return _TransformInclusiveScanInit()(
        __policy,
        std::move(__first),
        std::move(__last),
        std::move(__result),
        std::move(__reduce),
        __identity{},
        std::move(__init));
  }
};

template <class _ExecutionPolicy>
struct __transform_inclusive_scan<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy,
            class _ForwardIterator1,
            class _ForwardIterator2,
            class _BinaryOperation,
            class _UnaryOperation>
  [[nodiscard]] optional<_ForwardIterator2>
  operator()(_Policy&& __policy,
             _ForwardIterator1 __first,
             _ForwardIterator1 __last,
             _ForwardIterator2 __result,
             _BinaryOperation __reduce,
             _UnaryOperation __transform) const noexcept {
    if (__first != __last) {
      using _TransformInclusiveScanInit =
          __dispatch<__transform_inclusive_scan_init, __current_configuration, _ExecutionPolicy>;
      using _ValueType  = __iterator_value_type<_ForwardIterator1>;
      _ValueType __init = __transform(*__first);
      *__result++       = __init;
      if (++__first != __last)
        return _TransformInclusiveScanInit()(
            __policy,
            std::move(__first),
            std::move(__last),
            std::move(__result),
            std::move(__reduce),
            std::move(__transform),
            std::move(__init));
    }
    return __result;
  }
};

//////////////////////////////////////////////////////////////
// copy_if family
//////////////////////////////////////////////////////////////

template <class _ExecutionPolicy>
struct __remove_copy<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Tp>
  [[nodiscard]] optional<_ForwardOutIterator>
  operator()(_Policy&& __policy,
             _ForwardIterator __first,
             _ForwardIterator __last,
             _ForwardOutIterator __out_it,
             const _Tp& __value) const noexcept {
    using _CopyIf = __dispatch<__copy_if, __current_configuration, _ExecutionPolicy>;
    using _Ref    = __iterator_reference<_ForwardIterator>;
    return _CopyIf()(__policy, std::move(__first), std::move(__last), std::move(__out_it), [&](_Ref __element) {
      return !(__element == __value);
    });
  }
};

template <class _ExecutionPolicy>
struct __remove_copy_if<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _ForwardOutIterator, class _Pred>
  [[nodiscard]] optional<_ForwardOutIterator>
  operator()(_Policy&& __policy,
             _ForwardIterator __first,
             _ForwardIterator __last,
             _ForwardOutIterator __out_it,
             _Pred&& __pred) const noexcept {
    using _CopyIf = __dispatch<__copy_if, __current_configuration, _ExecutionPolicy>;
    return _CopyIf()(
        __policy, std::move(__first), std::move(__last), std::move(__out_it), std::not_fn(std::forward<_Pred>(__pred)));
  }
};

//////////////////////////////////////////////////////////////
// remove_if family
//////////////////////////////////////////////////////////////

template <class _ExecutionPolicy>
struct __remove<__composition_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Tp>
  [[nodiscard]] optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, const _Tp& __value) const noexcept {
    using _RemoveIf = __dispatch<__remove_if, __current_configuration, _ExecutionPolicy>;
    using _Ref      = __iterator_reference<_ForwardIterator>;
    return _RemoveIf()(__policy, std::move(__first), std::move(__last), [&](_Ref __element) {
      return __element == __value;
    });
  }
};

} // namespace __pstl
_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___PSTL_BACKENDS_COMPOSITION_H
