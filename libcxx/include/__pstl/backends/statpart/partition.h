//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___PSTL_BACKENDS_STATPART_PARTITION_H
#define _LIBCPP___PSTL_BACKENDS_STATPART_PARTITION_H

#include <__algorithm/min.h>
#include <__algorithm/move.h>
#include <__algorithm/partition.h>
#include <__algorithm/stable_partition.h>
#include <__config>
#include <__cstddef/size_t.h>
#include <__execution/is_execution_policy.h>
#include <__functional/not_fn.h>
#include <__iterator/concepts.h>
#include <__iterator/iterator_traits.h>
#include <__iterator/reverse_iterator.h>
#include <__memory/allocator.h>
#include <__memory/destroy.h>
#include <__memory/unique_ptr.h>
#include <__new/nothrow_t.h>
#include <__optional/nullopt_t.h>
#include <__optional/optional.h>
#include <__pstl/backend_fwd.h>
#include <__pstl/backends/statpart/basis.h>
#include <__pstl/backends/statpart/bitset.h>
#include <__pstl/backends/statpart/copy_if.h>
#include <__pstl/dispatch.h>
#include <__type_traits/is_assignable.h>
#include <__type_traits/is_constructible.h>
#include <__utility/move.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

#if _LIBCPP_STD_VER >= 17

_LIBCPP_BEGIN_NAMESPACE_STD

namespace __pstl {

template <class _ExecutionPolicy>
struct __stable_partition<__statpart_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _BidirectionalIterator, class _Predicate>
  optional<_BidirectionalIterator>
  operator()(_Policy&& __policy, _BidirectionalIterator __first, _BidirectionalIterator __last, _Predicate __pred)
      const noexcept {
    using _Value = __iterator_value_type<_BidirectionalIterator>;
    if constexpr (__is_parallel_execution_policy_v<_ExecutionPolicy> &&
                  __has_random_access_iterator_category_or_concept<_BidirectionalIterator>::value &&
                  is_move_constructible_v<_Value> && is_move_assignable_v<_Value>) {
      // First parallel pass: find the first element that is out of order.
      using _FindIf   = __dispatch<__find_if, __current_configuration, _ExecutionPolicy>;
      auto __find_ret = _FindIf()(__policy, __first, __last, std::not_fn(__pred));
      if (!__find_ret)
        return nullopt;

      // Don't touch the part of the range that's not changing; this minimizes unnecessary data movement.
      __first = std::move(*__find_ret);

      if (__first == __last)
        return __last; // Nothing to do.

      // Allocate the temporary buffer into which the elements will be partitioned in parallel.
      auto __tmp_destroy = [&](_Value* __ptr) {
        std::allocator<_Value>().deallocate(__ptr, __last - __first); // Deallocate the whole buffer
      };
      unique_ptr<_Value[], decltype(__tmp_destroy)> __tmp_values(nullptr, __tmp_destroy);
#  if _LIBCPP_HAS_EXCEPTIONS
      try {
#  endif // _LIBCPP_HAS_EXCEPTIONS
        __tmp_values.reset(std::allocator<_Value>().allocate(__last - __first));
#  if _LIBCPP_HAS_EXCEPTIONS
      } catch (bad_alloc&) {
        return nullopt; // Unable to allocate the temporary buffer, propagate the error.
      }
#  endif // _LIBCPP_HAS_EXCEPTIONS
      _Value* __tmp_first = __tmp_values.get();
      _Value* __tmp_last  = __tmp_first + (__last - __first);

      // Second parallel pass: partition all elements into the temporary buffer, moving them out of the input range.
      // The 'true' elements are placed starting at the beginning of the temporary buffer,
      // the 'false' are placed at starting the end in reversed iteration order.
      auto __ret = __statpart::__parallel_flagged_copy<__statpart::__output_kind::__move_construction>(
          __first,
          __last,
          __tmp_first,
          reverse_iterator<_Value*>(__tmp_last),
          [&](_BidirectionalIterator __f, _BidirectionalIterator __l, __statpart::__bitset_view __bs) {
            return __statpart::__count_and_cache_predicate_results(__f, __l, __pred, __bs);
          });
      if (!__ret)
        return nullopt;

      // Determine the position of partitioning point in the temporary buffer.
      _Value* __tmp_mid = __tmp_first + *__ret;

      // Third parallel pass: move the elements back into the input range and destroy the ones in the temp buffer.
      __statpart::__for_each(__tmp_first, __tmp_last, [&](_Value* __brick_first, _Value* __brick_last) {
        if (__brick_first < __tmp_mid) {
          // [__brick_first, __brick_last) overlaps with the 'true' elements; They can be moved in the same order.
          _Value* __true_last = std::min(__tmp_mid, __brick_last); // Exclude 'false' elements from [__tmp_mid, __last).
          std::move(__brick_first, __true_last, __first + (__brick_first - __tmp_first));
          std::destroy_n(__brick_first, __true_last - __brick_first);
          __brick_first = __true_last; // Trim the 'true' elements from the [__brick_first, __brick_last) range.
        }
        if (__brick_first < __brick_last) {
          // Any elements in [__brick_first, __brick_last) here belong to the 'false' partition.
          // Move them into the original range in reversed order.
          std::move(reverse_iterator<_Value*>(__brick_last),
                    reverse_iterator<_Value*>(__brick_first),
                    __first + *__ret + (__tmp_last - __brick_last));
          std::destroy_n(__brick_first, __brick_last - __brick_first);
        }
      });

      return __first + *__ret; // Return the partition point
    } else {
      return std::stable_partition(std::move(__first), std::move(__last), std::move(__pred));
    }
  }
};

template <class _ExecutionPolicy>
struct __partition<__statpart_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _BidirectionalIterator, class _Predicate>
  optional<_BidirectionalIterator>
  operator()(_Policy&& __policy, _BidirectionalIterator __first, _BidirectionalIterator __last, _Predicate __pred)
      const noexcept {
    using _Value = __iterator_value_type<_BidirectionalIterator>;
    if constexpr (__is_parallel_execution_policy_v<_ExecutionPolicy> &&
                  __has_random_access_iterator_category_or_concept<_BidirectionalIterator>::value &&
                  is_move_constructible_v<_Value> && is_move_assignable_v<_Value>) {
      // If the the iterator and the value are eligible for parallel processing - forward the call to the parallel
      // std::stable_partition.
      using _StablePartition = __stable_partition<__statpart_backend_tag, _ExecutionPolicy>;
      return _StablePartition()(std::move(__policy), std::move(__first), std::move(__last), std::move(__pred));
    } else {
      return std::partition(std::move(__first), std::move(__last), std::move(__pred));
    }
  }
};

} // namespace __pstl

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___PSTL_BACKENDS_STATPART_PARTITION_H
