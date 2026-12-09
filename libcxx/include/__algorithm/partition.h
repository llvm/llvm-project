//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___ALGORITHM_PARTITION_H
#define _LIBCPP___ALGORITHM_PARTITION_H

#include <__algorithm/iterator_operations.h>
#include <__bit/countr.h>
#include <__config>
#include <__iterator/iterator_traits.h>
#include <__type_traits/enable_if.h>
#include <__type_traits/is_constant_evaluated.h>
#include <__type_traits/is_trivially_copyable.h>
#include <__type_traits/remove_cvref.h>
#include <__utility/move.h>
#include <__utility/pair.h>
#include <cstdint>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

_LIBCPP_BEGIN_NAMESPACE_STD

template <class _Predicate, class _AlgPolicy, class _ForwardIterator, class _Sentinel>
_LIBCPP_CONSTEXPR_SINCE_CXX20 pair<_ForwardIterator, _ForwardIterator>
__partition_impl(_ForwardIterator __first, _Sentinel __last, _Predicate __pred, forward_iterator_tag) {
  while (true) {
    if (__first == __last)
      return std::make_pair(__first, __first);
    if (!__pred(*__first))
      break;
    ++__first;
  }

  _ForwardIterator __p = __first;
  while (++__p != __last) {
    if (__pred(*__p)) {
      _IterOps<_AlgPolicy>::iter_swap(__first, __p);
      ++__first;
    }
  }
  return std::make_pair(std::move(__first), std::move(__p));
}

template <class _Predicate, class _AlgPolicy, class _BidirectionalIterator, class _Sentinel>
_LIBCPP_CONSTEXPR_SINCE_CXX20 pair<_BidirectionalIterator, _BidirectionalIterator>
__partition_impl(_BidirectionalIterator __first, _Sentinel __sentinel, _Predicate __pred, bidirectional_iterator_tag) {
  _BidirectionalIterator __original_last = _IterOps<_AlgPolicy>::next(__first, __sentinel);
  _BidirectionalIterator __last          = __original_last;

  while (true) {
    while (true) {
      if (__first == __last)
        return std::make_pair(std::move(__first), std::move(__original_last));
      if (!__pred(*__first))
        break;
      ++__first;
    }
    do {
      if (__first == --__last)
        return std::make_pair(std::move(__first), std::move(__original_last));
    } while (!__pred(*__last));
    _IterOps<_AlgPolicy>::iter_swap(__first, __last);
    ++__first;
  }
}

inline _LIBCPP_HIDE_FROM_ABI uint64_t __partition_pack_mask64(const uint8_t (&__flags)[64]) _NOEXCEPT {
  uint64_t __w[8];
  __builtin_memcpy(__w, __flags, 64);
  uint64_t __any = (__w[0] | __w[1]) | (__w[2] | __w[3]) | (__w[4] | __w[5]) | (__w[6] | __w[7]);
  if (__any == 0)
    return 0;
  uint64_t __all = (__w[0] & __w[1]) & (__w[2] & __w[3]) & (__w[4] & __w[5]) & (__w[6] & __w[7]);
  if (__all == 0x0101010101010101ULL)
    return ~uint64_t(0);

  uint64_t __mask = 0;
#if defined(_LIBCPP_BIG_ENDIAN)
  for (int __i = 0; __i < 64; ++__i)
    __mask |= static_cast<uint64_t>(__flags[__i]) << __i;
#else
  const uint64_t __magic = 0x0102040810204080ULL;
  for (int __k = 0; __k < 8; ++__k) {
    uint64_t __byte_mask = (__w[__k] * __magic) >> 56;
    __mask |= __byte_mask << (__k * 8);
  }
#endif
  return __mask;
}

template <class _Predicate,
          class _AlgPolicy,
          class _RandomAccessIterator,
          class _Sentinel,
          __enable_if_t<__libcpp_is_contiguous_iterator<_RandomAccessIterator>::value &&
                            is_trivially_copyable<typename iterator_traits<_RandomAccessIterator>::value_type>::value &&
                            sizeof(typename iterator_traits<_RandomAccessIterator>::value_type) <= 16,
                        int> = 0>
_LIBCPP_HIDE_FROM_ABI _LIBCPP_CONSTEXPR_SINCE_CXX20 pair<_RandomAccessIterator, _RandomAccessIterator>
__partition_impl(_RandomAccessIterator __first, _Sentinel __sentinel, _Predicate __pred, random_access_iterator_tag) {
  _RandomAccessIterator __original_last = _IterOps<_AlgPolicy>::next(__first, __sentinel);
  _RandomAccessIterator __last          = __original_last;

  const int __block = 64;
  if (__libcpp_is_constant_evaluated() || (__last - __first) < 2 * __block) {
    auto __res = std::__partition_impl<_Predicate, _AlgPolicy>(
        std::move(__first), std::move(__last), __pred, bidirectional_iterator_tag());
    return std::make_pair(std::move(__res.first), std::move(__original_last));
  }

  uint64_t __mask_l = 0;
  uint64_t __mask_r = 0;

  while ((__last - __first) >= 2 * __block) {
    if (__mask_l == 0) {
      uint8_t __flags[__block];
      for (int __i = 0; __i < __block; ++__i)
        __flags[__i] = static_cast<uint8_t>(!static_cast<bool>(__pred(*(__first + __i))));
      uint64_t __m = std::__partition_pack_mask64(__flags);
      if (__m == 0) {
        __first += __block;
        continue;
      }
      __mask_l = __m;
    }
    if (__mask_r == 0) {
      _RandomAccessIterator __rb = __last - __block;
      uint8_t __flags[__block];
      for (int __i = 0; __i < __block; ++__i)
        __flags[__i] = static_cast<uint8_t>(static_cast<bool>(__pred(*(__rb + __i))));
      uint64_t __m = std::__partition_pack_mask64(__flags);
      if (__m == 0) {
        __last -= __block;
        continue;
      }
      __mask_r = __m;
    }

    _RandomAccessIterator __rb = __last - __block;
    // Fast path when both remaining masks are contiguous suffixes of 1s.
    if ((__mask_l | (__mask_l - 1)) == ~uint64_t(0) && (__mask_r | (__mask_r - 1)) == ~uint64_t(0)) {
      int __sl                   = std::__countr_zero(__mask_l);
      int __sr                   = std::__countr_zero(__mask_r);
      int __rem_l                = __block - __sl;
      int __rem_r                = __block - __sr;
      int __k                    = __rem_l < __rem_r ? __rem_l : __rem_r;
      _RandomAccessIterator __pl = __first + __sl;
      _RandomAccessIterator __pr = __rb + __sr;
      for (int __i = 0; __i < __k; ++__i)
        _IterOps<_AlgPolicy>::iter_swap(__pl + __i, __pr + __i);
      __mask_l = (__sl + __k == __block) ? uint64_t(0) : (~uint64_t(0) << (__sl + __k));
      __mask_r = (__sr + __k == __block) ? uint64_t(0) : (~uint64_t(0) << (__sr + __k));
      if (__mask_l == 0)
        __first += __block;
      if (__mask_r == 0)
        __last -= __block;
      continue;
    }

    do {
      int __il = std::__countr_zero(__mask_l);
      int __ir = std::__countr_zero(__mask_r);
      __mask_l &= __mask_l - 1;
      __mask_r &= __mask_r - 1;
      _IterOps<_AlgPolicy>::iter_swap(__first + __il, __rb + __ir);
    } while (__mask_l && __mask_r);

    if (__mask_l == 0)
      __first += __block;
    if (__mask_r == 0)
      __last -= __block;
  }

  // Drain any partially-consumed block without re-evaluating __pred on it.
  if (__mask_l != 0) {
    _RandomAccessIterator __mid = __first + __block;
    while (__mask_l && __last > __mid) {
      --__last;
      if (__pred(*__last)) {
        int __il = std::__countr_zero(__mask_l);
        __mask_l &= __mask_l - 1;
        _IterOps<_AlgPolicy>::iter_swap(__first + __il, __last);
      }
    }
    if (__mask_l != 0) {
      int __j = __block - 1;
      while (__mask_l) {
        uint64_t __bit = uint64_t(1) << __j;
        if (__mask_l & __bit) {
          __mask_l ^= __bit;
        } else {
          int __il = std::__countr_zero(__mask_l);
          __mask_l &= __mask_l - 1;
          _IterOps<_AlgPolicy>::iter_swap(__first + __il, __first + __j);
        }
        --__j;
      }
      return std::make_pair(__first + (__j + 1), std::move(__original_last));
    }
    __first = __mid;
  } else if (__mask_r != 0) {
    _RandomAccessIterator __mid = __last - __block;
    while (__mask_r && __first < __mid) {
      if (!__pred(*__first)) {
        int __ir = std::__countr_zero(__mask_r);
        __mask_r &= __mask_r - 1;
        _IterOps<_AlgPolicy>::iter_swap(__first, __mid + __ir);
      }
      ++__first;
    }
    if (__mask_r != 0) {
      int __j = 0;
      while (__mask_r) {
        uint64_t __bit = uint64_t(1) << __j;
        if (__mask_r & __bit) {
          __mask_r ^= __bit;
        } else {
          int __ir = std::__countr_zero(__mask_r);
          __mask_r &= __mask_r - 1;
          _IterOps<_AlgPolicy>::iter_swap(__mid + __j, __mid + __ir);
        }
        ++__j;
      }
      return std::make_pair(__mid + __j, std::move(__original_last));
    }
    __last = __mid;
  }

  auto __res = std::__partition_impl<_Predicate, _AlgPolicy>(
      std::move(__first), std::move(__last), __pred, bidirectional_iterator_tag());
  return std::make_pair(std::move(__res.first), std::move(__original_last));
}

template <class _AlgPolicy, class _ForwardIterator, class _Sentinel, class _Predicate, class _IterCategory>
inline _LIBCPP_CONSTEXPR_SINCE_CXX20 pair<_ForwardIterator, _ForwardIterator>
__partition(_ForwardIterator __first, _Sentinel __last, _Predicate&& __pred, _IterCategory __iter_category) {
  return std::__partition_impl<__remove_cvref_t<_Predicate>&, _AlgPolicy>(
      std::move(__first), std::move(__last), __pred, __iter_category);
}

template <class _ForwardIterator, class _Predicate>
inline _LIBCPP_CONSTEXPR_SINCE_CXX20 _ForwardIterator
partition(_ForwardIterator __first, _ForwardIterator __last, _Predicate __pred) {
  using _IterCategory = typename iterator_traits<_ForwardIterator>::iterator_category;
  auto __result = std::__partition<_ClassicAlgPolicy>(std::move(__first), std::move(__last), __pred, _IterCategory());
  return __result.first;
}

_LIBCPP_END_NAMESPACE_STD

_LIBCPP_POP_MACROS

#endif // _LIBCPP___ALGORITHM_PARTITION_H
