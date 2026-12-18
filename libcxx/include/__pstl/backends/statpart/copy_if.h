//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___PSTL_BACKENDS_STATPART_COPY_IF_H
#define _LIBCPP___PSTL_BACKENDS_STATPART_COPY_IF_H

#include <__algorithm/copy.h>
#include <__algorithm/copy_if.h>
#include <__algorithm/partition_copy.h>
#include <__algorithm/unique_copy.h>
#include <__bit/popcount.h>
#include <__config>
#include <__cstddef/size_t.h>
#include <__execution/is_execution_policy.h>
#include <__functional/operations.h>
#include <__iterator/concepts.h>
#include <__iterator/iterator_traits.h>
#include <__iterator/next.h>
#include <__iterator/prev.h>
#include <__memory/addressof.h>
#include <__memory/uninitialized_algorithms.h>
#include <__new/placement_new_delete.h>
#include <__optional/nullopt_t.h>
#include <__optional/optional.h>
#include <__pstl/backend_fwd.h>
#include <__pstl/backends/statpart/basis.h>
#include <__pstl/backends/statpart/bitset.h>
#include <__pstl/backends/statpart/decoupled_lookback.h>
#include <__type_traits/is_same.h>
#include <__utility/empty.h>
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

namespace __statpart {

// Applies the predicate to each element in [first, last), stores the results in the bitset and returns the number of
// 'true' responses of the predicate. Bitset is not required to be initialized before calling this function.
template <class _ForwardIterator, class _Pred>
size_t __count_and_cache_predicate_results(
    _ForwardIterator __first, _ForwardIterator __last, _Pred& __pred, __bitset_view __bitset) {
  size_t __occupied_count = 0;
  size_t* __bits_word_ptr = __bitset.__bits_;
  size_t __bits_word      = 0;
  size_t __bit_idx        = 0;
  for (; __first != __last; ++__first) {
    bool __pred_val = static_cast<bool>(__pred(*__first));
    __bits_word |= static_cast<size_t>(__pred_val) << __bit_idx; // Update the current word with this predicate result.
    if (++__bit_idx == __bitset_view::__bits_per_word_) {
      __occupied_count += std::__popcount(__bits_word); // Update the total occupancy with this word.
      *__bits_word_ptr++ = __bits_word;                 // Store the collected flags.
      __bits_word        = 0;
      __bit_idx          = 0;
    }
  }
  if (__bit_idx != 0) { // Process any leftovers in the current word.
    __occupied_count += std::__popcount(__bits_word);
    *__bits_word_ptr = __bits_word;
  }
  return __occupied_count;
}

// Applies the binary equality predicate to each pair (it-1, it) in [__first, __last), stores the results
// in the bitset and returns the number of 'false' responses of the predicate.
// Bitset is not required to be initialized before calling this function.
template <class _BidirectionalIterator, class _BinaryPredicate>
size_t __count_and_cache_adjacent_inequality(
    _BidirectionalIterator __first, _BidirectionalIterator __last, _BinaryPredicate& __pred, __bitset_view __bitset) {
  size_t __occupied_count = 0;
  size_t* __bits_word_ptr = __bitset.__bits_;
  size_t __bits_word      = 0;
  size_t __bit_idx        = 0;
  for (auto __prev = std::prev(__first); __first != __last; (void)++__prev, ++__first) {
    bool __inequal = !static_cast<bool>(__pred(*__prev, *__first));
    __bits_word |= static_cast<size_t>(__inequal) << __bit_idx; // Update the current word with this predicate result.
    if (++__bit_idx == __bitset_view::__bits_per_word_) {
      __occupied_count += std::__popcount(__bits_word); // Update the total occupancy with this word.
      *__bits_word_ptr++ = __bits_word;                 // Store the collected flags.
      __bits_word        = 0;
      __bit_idx          = 0;
    }
  }
  if (__bit_idx != 0) { // Process any leftovers in the current word.
    __occupied_count += std::__popcount(__bits_word);
    *__bits_word_ptr = __bits_word;
  }
  return __occupied_count;
}

// Used solely to distinguish real iterators from dummies that should be skipped.
struct __void_iterator_tag {};

// Values in this enumeration specify how the elements will be transferred in __flagged_copy().
enum class __output_kind {
  // Elements will be transferred via copy-assignment. Original elements are unchanged afterwards.
  __copy_assignment,
  // Elements will be transferred via move-construction. Original elements are in moved-from state afterwards.
  __move_construction
};

// Copies the elements from [first, last) into [__out_true, ...) and [__optional_out_false, ...) depending on the flag
// values in the bitset. In case `__optional_out_false` is `__void_iterator_tag`, the `false` branch is dropped
// entirely.
template <__output_kind _Kind,
          class _RandomAccessIterator,
          class _RandomAccessOutputIterator1,
          class _OptionalRandomAccessOutputIterator2>
void __flagged_copy(_RandomAccessIterator __first,
                    _RandomAccessIterator __last,
                    _RandomAccessOutputIterator1 __out_true,
                    _OptionalRandomAccessOutputIterator2 __optional_out_false,
                    size_t __true_count,
                    __bitset_view __bitset) {
  auto __output_single = [](auto __src_it, auto __dst_it) {
    auto __iter_move = [](auto&& __iter) -> decltype(auto) { return std::move(*__iter); };
    if constexpr (_Kind == __output_kind::__copy_assignment)
      *__dst_it = *__src_it;
    else if constexpr (_Kind == __output_kind::__move_construction)
      ::new (static_cast<void*>(std::addressof(*__dst_it)))
          __iterator_value_type<decltype(__dst_it)>(__iter_move(__src_it));
    else
      static_assert(false, "Unexpected output kind");
  };
  auto __output_range = [](auto __src_first, auto __src_last, auto __dst_first) {
    if constexpr (_Kind == __output_kind::__copy_assignment)
      std::copy(__src_first, __src_last, __dst_first);
    else if constexpr (_Kind == __output_kind::__move_construction)
      std::uninitialized_move(__src_first, __src_last, __dst_first);
    else
      static_assert(false, "Unexpected output kind");
  };

  // First check for the edge-cases when all flags are either 'true' or 'false'.
  // This allows to skip per-element bitflags checks and perform a bulk transfer.
  if (__true_count == 0) {
    // Edge case: all elements go into `__optional_out_false` if it's not a fake stub.
    if constexpr (!is_same_v<_OptionalRandomAccessOutputIterator2, __void_iterator_tag>)
      __output_range(__first, __last, __optional_out_false);
    return;
  }
  if (__true_count == static_cast<size_t>(__last - __first)) {
    // Edge case: all elements go into `__out_true`.
    __output_range(__first, __last, __out_true);
    return;
  }

  // General case: check a bitflag per each element before performing a transfer.
  size_t __local_idx = 0;
  for (auto __it = __first; __it != __last; ++__it) {
    if (__bitset.__test(__local_idx)) {
      __output_single(__it, __out_true);
      ++__out_true;
    } else if constexpr (!is_same_v<_OptionalRandomAccessOutputIterator2, __void_iterator_tag>) {
      __output_single(__it, __optional_out_false);
      ++__optional_out_false;
    }
    ++__local_idx;
  }
}

// __parallel_flagged_copy() is a generalization of a parallel copy_if.
// Instead of taking in a predicate that's applied to every element, it takes in an abstract flagger
// that is called with an entire chunk range and populates the bit flags.
// This function takes an optional second output iterator, which will be used to store elements with 'false' bitflags.
// With this abstraction, the algorithm can accommodate copy_if, unique_copy and partition_copy.
template <__output_kind _Kind,
          class _RandomAccessIterator,
          class _RandomAccessOutputIterator1,
          class _OptionalRandomAccessOutputIterator2,
          class _Flagger>
optional<size_t> __parallel_flagged_copy(
    _RandomAccessIterator __first,
    _RandomAccessIterator __last,
    _RandomAccessOutputIterator1 __result_true,
    _OptionalRandomAccessOutputIterator2 __result_false,
    _Flagger __flagger) {
  // Each worker needs a scratch memory to keep the bitflags to avoid calling the user predicate twice per element,
  // thus the setup callbacks allocates a dynamic bitset with enough storage for every worker.
  auto __setup = [](size_t __max_workers_count, size_t __max_partition_size) {
    return __statpart::__make_sharded_dynamic_bitset(__max_workers_count, __max_partition_size);
  };

  // This final count of the elements copied into `__result_true`, it will be filled by either scan_head or scan_tail
  // and returned to the caller.
  size_t __out_true_count = 0;

  // Advances an iterator by the specified distance in case it's not a fake stub, otherwise returns the dummy as-is.
  auto __advance = [](_OptionalRandomAccessOutputIterator2 __iter, size_t __distance) {
    if constexpr (is_same_v<_OptionalRandomAccessOutputIterator2, __void_iterator_tag>)
      return __iter;
    else
      return __iter + __distance;
  };

  auto __scan_head =
      [&](__statpart::__sharded_dynamic_bitset& __ctx,
          size_t __worker_idx,
          _RandomAccessIterator __chunk_first,
          _RandomAccessIterator __chunk_last,
          __statpart::__decoupled_lookback_partition<size_t>* __optional_lookback_partition) {
        // Acquire the local scratch memory.
        __statpart::__bitset_view __bitset = __ctx.__shard(__worker_idx);

        // Populate the bitset for each of the elements in the chunk and get the occupancy.
        size_t __true_count = __flagger(__chunk_first, __chunk_last, __bitset);

        // If we're not the only chunk - publish the final occupancy.
        if (__optional_lookback_partition != nullptr) {
          __optional_lookback_partition->__construct_inclusive_prefix(__true_count);
        }

        // Copy the elements depending on the bitset flags.
        __statpart::__flagged_copy<_Kind>(
            __chunk_first, __chunk_last, __result_true, __result_false, __true_count, __bitset);

        // If we're the last chunk - also report the final occupancy.
        if (__optional_lookback_partition == nullptr) {
          __out_true_count = __true_count;
        }
      };

  auto __scan_middle =
      [&](__statpart::__sharded_dynamic_bitset& __ctx,
          size_t __worker_idx,
          _RandomAccessIterator __chunk_first,
          _RandomAccessIterator __chunk_last,
          __statpart::__decoupled_lookback_partition<size_t>* __lookback_partition) {
        // Acquire the local scratch memory.
        __statpart::__bitset_view __bitset = __ctx.__shard(__worker_idx);

        // Populate the bitset for each of the elements in the chunk and get the occupancy.
        size_t __true_count = __flagger(__chunk_first, __chunk_last, __bitset);

        // Publish the occupancy as a local aggregate first.
        __lookback_partition->__construct_aggregate(__true_count);

        // Obtain the exclusive prefix.
        __statpart::__decoupled_lookback_partition<size_t>* __prev_partition = __lookback_partition - 1;
        size_t __exclusive_prefix =
            (__prev_partition->__acquire_available_status() & __statpart::__decoupled_lookback_status_prefix_available)
                ? __prev_partition->__inclusive_prefix()
                : __statpart::__calculate_inclusive_prefix_of_partition(__prev_partition, plus<>{});

        // Publish the final occupancy.
        __lookback_partition->__construct_inclusive_prefix(__exclusive_prefix + __true_count);

        // Copy the elements depending on the bitset flags.
        __statpart::__flagged_copy<_Kind>(
            __chunk_first,
            __chunk_last,
            __result_true + __exclusive_prefix,
            __advance(__result_false, ((__chunk_first - __first) - __exclusive_prefix)),
            __true_count,
            __bitset);
      };

  auto __scan_tail =
      [&](__statpart::__sharded_dynamic_bitset& __ctx,
          size_t __worker_idx,
          _RandomAccessIterator __chunk_first,
          _RandomAccessIterator __chunk_last,
          __statpart::__decoupled_lookback_partition<size_t>* __nonexistent_lookback_partition) {
        // Acquire the local scratch memory.
        __statpart::__bitset_view __bitset = __ctx.__shard(__worker_idx);

        // Populate the bitset for each of the elements in the chunk and get the occupancy.
        size_t __true_count = __flagger(__chunk_first, __chunk_last, __bitset);

        // Obtain the exclusive prefix.
        __statpart::__decoupled_lookback_partition< size_t >* __prev_partition = __nonexistent_lookback_partition - 1;
        size_t __exclusive_prefix =
            (__prev_partition->__acquire_available_status() & __statpart::__decoupled_lookback_status_prefix_available)
                ? __prev_partition->__inclusive_prefix()
                : __statpart::__calculate_inclusive_prefix_of_partition(__prev_partition, plus<>{});

        // Copy the elements depending on the bitset flags.
        __statpart::__flagged_copy<_Kind>(
            __chunk_first,
            __chunk_last,
            __result_true + __exclusive_prefix,
            __advance(__result_false, ((__chunk_first - __first) - __exclusive_prefix)),
            __true_count,
            __bitset);

        // Report the final occupancy.
        __out_true_count = __exclusive_prefix + __true_count;
      };

  auto __ret = __statpart::__lookback_scan<size_t>(__first, __last, __setup, __scan_head, __scan_middle, __scan_tail);
  if (!__ret)
    return nullopt;
  return __out_true_count;
}

} // namespace __statpart

template <class _ExecutionPolicy>
struct __copy_if<__statpart_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Pred>
  optional<_ForwardIterator2>
  operator()(_Policy&&, _ForwardIterator1 __first, _ForwardIterator1 __last, _ForwardIterator2 __result, _Pred __pred)
      const noexcept {
    if constexpr (__is_parallel_execution_policy_v<_ExecutionPolicy> &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator1>::value &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator2>::value) {
      auto __ret = __statpart::__parallel_flagged_copy<__statpart::__output_kind::__copy_assignment>(
          std::move(__first),
          std::move(__last),
          __result,
          __statpart::__void_iterator_tag{},
          [&](_ForwardIterator1 __f, _ForwardIterator1 __l, __statpart::__bitset_view __bs) {
            return __statpart::__count_and_cache_predicate_results(__f, __l, __pred, __bs);
          });
      if (!__ret)
        return nullopt;
      return __result + *__ret;
    } else {
      return std::copy_if(std::move(__first), std::move(__last), std::move(__result), std::move(__pred));
    }
  }
};

template <class _ExecutionPolicy>
struct __unique_copy<__statpart_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _BinaryPredicate>
  optional<_ForwardIterator2>
  operator()(_Policy&&,
             _ForwardIterator1 __first,
             _ForwardIterator1 __last,
             _ForwardIterator2 __result,
             _BinaryPredicate __pred) const noexcept {
    if constexpr (__is_parallel_execution_policy_v<_ExecutionPolicy> &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator1>::value &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator2>::value) {
      if (__last == __first)
        return __result; // Nothing to do.
      auto __ret = __statpart::__parallel_flagged_copy<__statpart::__output_kind::__copy_assignment>(
          std::next(__first),
          std::move(__last),
          std::next(__result),
          __statpart::__void_iterator_tag{},
          [&](_ForwardIterator1 __f, _ForwardIterator1 __l, __statpart::__bitset_view __bs) {
            return __statpart::__count_and_cache_adjacent_inequality(__f, __l, __pred, __bs);
          });
      if (!__ret)
        return nullopt;

      // Copy the first element only after the main copy finishes to ensure correctness in case of a bad_alloc.
      *__result = *__first;
      return __result + *__ret + 1;
    } else {
      return std::unique_copy(std::move(__first), std::move(__last), std::move(__result), std::move(__pred));
    }
  }
};

template <class _ExecutionPolicy>
struct __partition_copy<__statpart_backend_tag, _ExecutionPolicy> {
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
    if constexpr (__is_parallel_execution_policy_v<_ExecutionPolicy> &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator>::value &&
                  __has_random_access_iterator_category_or_concept<_ForwardOutIterator1>::value &&
                  __has_random_access_iterator_category_or_concept<_ForwardOutIterator2>::value) {
      auto __ret = __statpart::__parallel_flagged_copy<__statpart::__output_kind::__copy_assignment>(
          __first,
          __last,
          __out_true,
          __out_false,
          [&](_ForwardIterator __f, _ForwardIterator __l, __statpart::__bitset_view __bs) {
            return __statpart::__count_and_cache_predicate_results(__f, __l, __pred, __bs);
          });
      if (!__ret)
        return nullopt;

      return pair<_ForwardOutIterator1, _ForwardOutIterator2>{
          __out_true + *__ret, __out_false + ((__last - __first) - *__ret)};
    } else {
      return std::partition_copy(
          std::move(__first), std::move(__last), std::move(__out_true), std::move(__out_false), std::move(__pred));
    }
  }
};

} // namespace __pstl

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___PSTL_BACKENDS_STATPART_COPY_IF_H
