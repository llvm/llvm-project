//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___PSTL_BACKENDS_STATPART_INCLUDES_H
#define _LIBCPP___PSTL_BACKENDS_STATPART_INCLUDES_H

#include <__algorithm/includes.h>
#include <__algorithm/lower_bound.h>
#include <__algorithm/upper_bound.h>
#include <__config>
#include <__execution/is_execution_policy.h>
#include <__iterator/concepts.h>
#include <__iterator/iterator_traits.h>
#include <__optional/nullopt_t.h>
#include <__optional/optional.h>
#include <__pstl/backend_fwd.h>
#include <__pstl/backends/statpart/any_of.h>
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
struct __includes<__statpart_backend_tag, _ExecutionPolicy> {
  template <class _Policy, class _ForwardIterator1, class _ForwardIterator2, class _Compare>
  optional<bool>
  operator()(_Policy&&,
             _ForwardIterator1 __first1,
             _ForwardIterator1 __last1,
             _ForwardIterator2 __first2,
             _ForwardIterator2 __last2,
             _Compare __comp) const noexcept {
    if constexpr (__is_parallel_execution_policy_v<_ExecutionPolicy> &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator1>::value &&
                  __has_random_access_iterator_category_or_concept<_ForwardIterator2>::value) {
      // Check for an early return shortcut if the first input range is shorter than the second.
      if ((__last1 - __first1) < (__last2 - __first2))
        return false; // Second range cannot be a subsequence of a smaller first range.

      // Split the second range into partitions and check for any non-inclusions of them in the first range.
      // The partitions are adjusted such that any sequence of equivalent elements is contained within a single
      // partition.
      auto __ret = __statpart::__parallel_or(
          __first2,
          __last2,
          [__first1, __last1, __first2, __last2, &__comp](
              _ForwardIterator2 __brick_first, _ForwardIterator2 __brick_last) {
            // 1st: trim __brick_last so that a sequence of equivalent elements is not split across partitions.
            if (__brick_last < __last2) {
              __brick_last = std::lower_bound(__brick_first, __brick_last, *__brick_last, __comp);
              if (__brick_first == __brick_last)
                return false; // This partition is fully absorbed by a neighbour to the right.
            }

            // 2nd: expand the __brick_first to left so that a sequence of equivalent elements is not split across
            // partitions.
            __brick_first = std::lower_bound(__first2, __brick_first, *__brick_first, __comp);

            // 3rd: find a subrange within the first input where the equivalent elements can be located.
            _ForwardIterator1 __trimmed_first1 = std::lower_bound(__first1, __last1, *__brick_first, __comp);
            _ForwardIterator1 __trimmed_last1 =
                std::upper_bound(__trimmed_first1, __last1, *(__brick_last - 1), __comp);

            // Check for an early return shortcut if the first subrange is shorter.
            if ((__trimmed_last1 - __trimmed_first1) < (__brick_last - __brick_first))
              return true; // Second subrange cannot be a subsequence of a smaller first subrange.

            // 4th: look for a non-inclusion within the segment of the first range where a potential match can be.
            return !std::includes(__trimmed_first1, __trimmed_last1, __brick_first, __brick_last, __comp);
          });

      if (!__ret)
        return nullopt; // Failed to run the parallel algorithm, propagate the error.

      // The second range is a subsequence of the first range if there is no partitions with elements missing in the
      // first range.
      return !*__ret;
    } else {
      return std::includes(
          std::move(__first1), std::move(__last1), std::move(__first2), std::move(__last2), std::move(__comp));
    }
  }
};

} // namespace __pstl

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 17

_LIBCPP_POP_MACROS

#endif // _LIBCPP___PSTL_BACKENDS_STATPART_INCLUDES_H
