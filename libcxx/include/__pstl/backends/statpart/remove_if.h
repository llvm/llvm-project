//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___PSTL_BACKENDS_STATPART_REMOVE_IF_H
#define _LIBCPP___PSTL_BACKENDS_STATPART_REMOVE_IF_H

#include <__algorithm/remove_if.h>
#include <__config>
#include <__cstddef/size_t.h>
#include <__execution/is_execution_policy.h>
#include <__functional/not_fn.h>
#include <__functional/operations.h>
#include <__iterator/concepts.h>
#include <__iterator/iterator_traits.h>
#include <__memory/allocator.h>
#include <__memory/construct_at.h>
#include <__memory/destroy.h>
#include <__memory/unique_ptr.h>
#include <__new/nothrow_t.h>
#include <__optional/nullopt_t.h>
#include <__optional/optional.h>
#include <__pstl/backend_fwd.h>
#include <__pstl/backends/statpart/basis.h>
#include <__pstl/backends/statpart/bitset.h>
#include <__pstl/backends/statpart/copy_if.h>
#include <__pstl/backends/statpart/decoupled_lookback.h>
#include <__pstl/dispatch.h>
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

namespace __statpart {

// Moves the elements from [first, last) into [result, ...) depending on the flag values in the bitset.
// Returns the end iterator of the destination range.
template <class _ForwardIterator1, class _ForwardIterator2>
_ForwardIterator2 __flagged_move_construct(
    _ForwardIterator1 __first, _ForwardIterator1 __last, _ForwardIterator2 __result, __bitset_view __bitset) {
  using _Value     = __iterator_value_type<_ForwardIterator1>;
  auto __iter_move = [](auto&& __iter) -> decltype(auto) { return std::move(*__iter); };
  for (size_t __local_idx = 0; __first != __last; (void)++__local_idx, ++__first) {
    if (__bitset.__test(__local_idx)) {
      ::new (static_cast<void*>(std::addressof(*__result))) _Value(__iter_move(__first));
      ++__result;
    }
  }
  return __result;
}

} // namespace __statpart

template <class _ExecutionPolicy>
struct __remove_if<__statpart_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator, class _Predicate>
  optional<_ForwardIterator>
  operator()(_Policy&& __policy, _ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) const noexcept {
    using _Value = __iterator_value_type<_ForwardIterator>;
    if constexpr (__is_parallel_execution_policy_v<_ExecutionPolicy> &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator>::value &&
                  is_move_constructible_v<_Value>) {
      // Find the first element that should be removed.
      using _FindIf   = __dispatch<__find_if, __current_configuration, _Policy>;
      auto __find_ret = _FindIf()(__policy, __first, __last, __pred);
      if (!__find_ret)
        return nullopt;

      // Don't touch the part of the range that's not changing; this minimizes unnecessary data movement.
      __first = std::move(*__find_ret);

      if (__first == __last)
        return __last; // Nothing to do.

      // Iterator into the temporary buffer that communicates the final number of the elements.
      _Value* __tmp_last = nullptr;

      // Allocate the temporary buffer into which the kept elements will be moved.
      auto __tmp_destroy = [&](_Value* __ptr) {
        std::destroy_n(__ptr, __tmp_last - __ptr);                    // Destroy only the constructed elements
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
      __tmp_last          = __tmp_first;

      // The condition to preserve the element (i.e. move it into the temporary buffer and then back) is the negation of
      // the removal predicate.
      auto __not_pred = std::not_fn(std::move(__pred));

      // Each worker needs scratch memory to keep the bitflags to avoid calling the user predicate twice per element,
      // thus the setup callback allocates a dynamic bitset with enough storage for every worker.
      auto __setup = [](size_t __max_workers_count, size_t __max_partition_size) {
        return __statpart::__make_sharded_dynamic_bitset(__max_workers_count, __max_partition_size);
      };

      auto __scan_head =
          [&](__statpart::__sharded_dynamic_bitset& __ctx,
              size_t __worker_idx,
              _ForwardIterator __chunk_first,
              _ForwardIterator __chunk_last,
              __statpart::__decoupled_lookback_partition<size_t>* __optional_lookback_partition) {
            // Acquire the local scratch memory.
            __statpart::__bitset_view __bitset = __ctx.__shard(__worker_idx);

            // Populate the bitset for each of the elements in the chunk and get the occupancy.
            size_t __occupied_count =
                __statpart::__count_and_cache_predicate_results(__chunk_first, __chunk_last, __not_pred, __bitset);

            // If we're not the only chunk - publish the final occupancy.
            if (__optional_lookback_partition != nullptr) {
              __optional_lookback_partition->__construct_inclusive_prefix(__occupied_count);
            }

            // Move the elements depending on the bitset flags, but skip the operation in case of zero occupancy.
            _Value* __chunk_result =
                __occupied_count > 0
                    ? __statpart::__flagged_move_construct(__chunk_first, __chunk_last, __tmp_first, __bitset)
                    : __tmp_first;

            // If we're the last chunk - also report the position of the last iterator in the temporary range.
            if (__optional_lookback_partition == nullptr) {
              __tmp_last = __chunk_result;
            }
          };

      auto __scan_middle = [&](__statpart::__sharded_dynamic_bitset& __ctx,
                               size_t __worker_idx,
                               _ForwardIterator __chunk_first,
                               _ForwardIterator __chunk_last,
                               __statpart::__decoupled_lookback_partition<size_t>* __lookback_partition) {
        // Acquire the local scratch memory.
        __statpart::__bitset_view __bitset = __ctx.__shard(__worker_idx);

        // Populate the bitset for each of the elements in the chunk and get the occupancy.
        size_t __occupied_count =
            __statpart::__count_and_cache_predicate_results(__chunk_first, __chunk_last, __not_pred, __bitset);

        // Publish the occupancy as a local aggregate first.
        __lookback_partition->__construct_aggregate(__occupied_count);

        // Obtain the exclusive prefix.
        __statpart::__decoupled_lookback_partition<size_t>* __prev_partition = __lookback_partition - 1;
        size_t __exclusive_prefix =
            (__prev_partition->__acquire_available_status() & __statpart::__decoupled_lookback_status_prefix_available)
                ? __prev_partition->__inclusive_prefix()
                : __statpart::__calculate_inclusive_prefix_of_partition(__prev_partition, plus<>{});

        // Publish the final occupancy.
        __lookback_partition->__construct_inclusive_prefix(__exclusive_prefix + __occupied_count);

        // Move the elements depending on the bitset flags, but skip the operation in case of zero occupancy.
        if (__occupied_count > 0)
          __statpart::__flagged_move_construct(__chunk_first, __chunk_last, __tmp_first + __exclusive_prefix, __bitset);
      };

      auto __scan_tail = [&](__statpart::__sharded_dynamic_bitset& __ctx,
                             size_t __worker_idx,
                             _ForwardIterator __chunk_first,
                             _ForwardIterator __chunk_last,
                             __statpart::__decoupled_lookback_partition<size_t>* __nonexistent_lookback_partition) {
        // Acquire the local scratch memory.
        __statpart::__bitset_view __bitset = __ctx.__shard(__worker_idx);

        // Populate the bitset for each of the elements in the chunk and get the occupancy.
        size_t __occupied_count =
            __statpart::__count_and_cache_predicate_results(__chunk_first, __chunk_last, __not_pred, __bitset);

        // Obtain the exclusive prefix.
        __statpart::__decoupled_lookback_partition< size_t >* __prev_partition = __nonexistent_lookback_partition - 1;
        size_t __exclusive_prefix =
            (__prev_partition->__acquire_available_status() & __statpart::__decoupled_lookback_status_prefix_available)
                ? __prev_partition->__inclusive_prefix()
                : __statpart::__calculate_inclusive_prefix_of_partition(__prev_partition, plus<>{});

        // Move the elements depending on the bitset flags, but skip the operation in case of zero occupancy.
        _Value* __chunk_result =
            __occupied_count > 0
                ? __statpart::__flagged_move_construct(
                      __chunk_first, __chunk_last, __tmp_first + __exclusive_prefix, __bitset)
                : __tmp_first + __exclusive_prefix;

        // Report the position of the last iterator in the temporary range.
        __tmp_last = __chunk_result;
      };

      // Move all non-removed elements into the temporary buffer.
      auto __ret =
          __statpart::__lookback_scan<size_t>(__first, __last, __setup, __scan_head, __scan_middle, __scan_tail);
      if (!__ret)
        return nullopt;

      // Move the elements back from the temporary buffer into the original input range.
      using _Move = __dispatch<__move, __current_configuration, _Policy>;
      return _Move()(__policy, __tmp_first, __tmp_last, __first);

    } else {
      return std::remove_if(std::move(__first), std::move(__last), std::move(__pred));
    }
  }
};

} // namespace __pstl

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___PSTL_BACKENDS_STATPART_REMOVE_IF_H
