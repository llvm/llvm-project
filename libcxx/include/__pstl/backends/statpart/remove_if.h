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
#include <__iterator/concepts.h>
#include <__iterator/iterator_traits.h>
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

      // Perform a parallel copy_if, moving the "surviving" elements into the temporary buffer.
      auto __ret = __statpart::__parallel_flagged_copy<__statpart::__transfer_kind::__move_construction>(
          __first,
          __last,
          __tmp_first,
          __statpart::__void_iterator_tag{},
          [&](_ForwardIterator __f, _ForwardIterator __l, __statpart::__bitset_view __bs) {
            return __statpart::__count_and_cache_predicate_results(__f, __l, __not_pred, __bs);
          });
      if (!__ret)
        return nullopt;

      // Update the final position in the temporary buffer based on the returned occupancy.
      __tmp_last = __tmp_first + *__ret;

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
