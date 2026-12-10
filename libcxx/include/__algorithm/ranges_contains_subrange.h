//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___ALGORITHM_RANGES_CONTAINS_SUBRANGE_H
#define _LIBCPP___ALGORITHM_RANGES_CONTAINS_SUBRANGE_H

#include <__algorithm/ranges_equal.h>
#include <__algorithm/ranges_find.h>
#include <__algorithm/ranges_find_if.h>
#include <__config>
#include <__functional/identity.h>
#include <__functional/ranges_operations.h>
#include <__functional/reference_wrapper.h>
#include <__iterator/concepts.h>
#include <__iterator/distance.h>
#include <__iterator/incrementable_traits.h>
#include <__iterator/indirectly_comparable.h>
#include <__iterator/iterator_traits.h>
#include <__iterator/next.h>
#include <__iterator/projected.h>
#include <__ranges/access.h>
#include <__ranges/concepts.h>
#include <__type_traits/desugars_to.h>
#include <__type_traits/invoke.h>
#include <__type_traits/is_same.h>
#include <__utility/forward.h>
#include <__utility/move.h>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

#if _LIBCPP_STD_VER >= 23

_LIBCPP_BEGIN_NAMESPACE_STD

namespace ranges {
struct __contains_subrange {
  struct __unknown_size {};

  template <class _Iter1, class _Sent1, class _Value2, class _Pred, class _Proj1, class _Proj2>
  static constexpr _Iter1 __find_first_match(
      _Iter1 __first1, _Sent1 __last1, _Value2&& __value2, _Pred& __pred, _Proj1& __proj1, _Proj2& __proj2) {
    if constexpr (__desugars_to_v<__equal_tag, _Pred, iter_reference_t<_Iter1>, _Value2> &&
                  __is_identity<_Proj2>::value &&
                  requires { ranges::find(std::move(__first1), __last1, __value2, std::ref(__proj1)); }) {
      return ranges::find(std::move(__first1), std::move(__last1), __value2, std::ref(__proj1));
    } else {
      auto&& __projected2 = std::__invoke(__proj2, std::forward<_Value2>(__value2));
      return ranges::find_if(
          std::move(__first1),
          std::move(__last1),
          [&](auto&& __projected1) -> bool {
            return std::__invoke(__pred, std::forward<decltype(__projected1)>(__projected1), __projected2);
          },
          std::ref(__proj1));
    }
  }

  template <class _Iter1,
            class _Sent1,
            class _Iter2,
            class _Sent2,
            class _Pred,
            class _Proj1,
            class _Proj2,
            class _Size1,
            class _Size2>
  static constexpr bool __contains_subrange_impl(
      _Iter1 __first1,
      _Sent1 __last1,
      _Iter2 __first2,
      _Sent2 __last2,
      _Pred& __pred,
      _Proj1& __proj1,
      _Proj2& __proj2,
      _Size1 __size1,
      _Size2 __size2) {
    constexpr bool __size1_known = !is_same_v<_Size1, __unknown_size>;
    constexpr bool __size2_known = !is_same_v<_Size2, __unknown_size>;

    if (__first2 == __last2)
      return true;

    if constexpr (__size1_known && __size2_known) {
      if (__size1 < __size2)
        return false;

      if (__size1 == __size2)
        return ranges::equal(
            std::move(__first1),
            std::move(__last1),
            std::move(__first2),
            std::move(__last2),
            std::ref(__pred),
            std::ref(__proj1),
            std::ref(__proj2));
    }

    _Iter2 __second2 = ranges::next(__first2);

    if (__second2 == __last2)
      return __find_first_match(std::move(__first1), __last1, *__first2, __pred, __proj1, __proj2) != __last1;

    if constexpr (__size1_known && __size2_known && random_access_iterator<_Iter1>) {
      const auto __n      = static_cast<iter_difference_t<_Iter1>>(__size2);
      _Iter1 __last_start = __first1 + (static_cast<iter_difference_t<_Iter1>>(__size1) - __n + 1);
      while (true) {
        __first1 = __find_first_match(std::move(__first1), __last_start, *__first2, __pred, __proj1, __proj2);
        if (__first1 == __last_start)
          return false;
        if (ranges::equal(
                __first1 + 1,
                __first1 + __n,
                __second2,
                __last2,
                std::ref(__pred),
                std::ref(__proj1),
                std::ref(__proj2)))
          return true;
        ++__first1;
      }
    } else {
      while (true) {
        __first1 = __find_first_match(std::move(__first1), __last1, *__first2, __pred, __proj1, __proj2);
        if (__first1 == __last1)
          return false;

        _Iter1 __m1 = __first1;
        _Iter2 __m2 = __second2;
        while (true) {
          if (__m2 == __last2)
            return true;
          if (++__m1 == __last1)
            return false;
          if (!std::__invoke(__pred, std::__invoke(__proj1, *__m1), std::__invoke(__proj2, *__m2)))
            break;
          ++__m2;
        }
        ++__first1;
      }
    }
  }

  template <forward_iterator _Iter1,
            sentinel_for<_Iter1> _Sent1,
            forward_iterator _Iter2,
            sentinel_for<_Iter2> _Sent2,
            class _Pred  = ranges::equal_to,
            class _Proj1 = identity,
            class _Proj2 = identity>
    requires indirectly_comparable<_Iter1, _Iter2, _Pred, _Proj1, _Proj2>
  [[nodiscard]] constexpr bool static operator()(
      _Iter1 __first1,
      _Sent1 __last1,
      _Iter2 __first2,
      _Sent2 __last2,
      _Pred __pred   = {},
      _Proj1 __proj1 = {},
      _Proj2 __proj2 = {}) {
    auto __size1 = [&] {
      if constexpr (sized_sentinel_for<_Sent1, _Iter1>)
        return ranges::distance(__first1, __last1);
      else
        return __unknown_size{};
    }();
    auto __size2 = [&] {
      if constexpr (sized_sentinel_for<_Sent2, _Iter2>)
        return ranges::distance(__first2, __last2);
      else
        return __unknown_size{};
    }();
    return __contains_subrange_impl(
        std::move(__first1),
        std::move(__last1),
        std::move(__first2),
        std::move(__last2),
        __pred,
        __proj1,
        __proj2,
        __size1,
        __size2);
  }

  template <forward_range _Range1,
            forward_range _Range2,
            class _Pred  = ranges::equal_to,
            class _Proj1 = identity,
            class _Proj2 = identity>
    requires indirectly_comparable<iterator_t<_Range1>, iterator_t<_Range2>, _Pred, _Proj1, _Proj2>
  [[nodiscard]] constexpr bool static
  operator()(_Range1&& __range1, _Range2&& __range2, _Pred __pred = {}, _Proj1 __proj1 = {}, _Proj2 __proj2 = {}) {
    auto __size1 = [&] {
      if constexpr (sized_range<_Range1>)
        return ranges::distance(__range1);
      else
        return __unknown_size{};
    }();
    auto __size2 = [&] {
      if constexpr (sized_range<_Range2>)
        return ranges::distance(__range2);
      else
        return __unknown_size{};
    }();
    return __contains_subrange_impl(
        ranges::begin(__range1),
        ranges::end(__range1),
        ranges::begin(__range2),
        ranges::end(__range2),
        __pred,
        __proj1,
        __proj2,
        __size1,
        __size2);
  }
};

inline namespace __cpo {
inline constexpr auto contains_subrange = __contains_subrange{};
} // namespace __cpo
} // namespace ranges

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_STD_VER >= 23

_LIBCPP_POP_MACROS

#endif // _LIBCPP___ALGORITHM_RANGES_CONTAINS_SUBRANGE_H
