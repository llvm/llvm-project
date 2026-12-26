// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBCPP___ALGORITHM_SIMD_SORT_H
#define _LIBCPP___ALGORITHM_SIMD_SORT_H

#include <__algorithm/simd_utils.h>
#include <__config>
#include <__cstddef/size_t.h>
#include <__memory/addressof.h>
#include <__type_traits/conditional.h>
#include <__type_traits/desugars_to.h>
#include <__type_traits/is_const.h>
#include <__type_traits/is_floating_point.h>
#include <__type_traits/is_integral.h>
#include <__type_traits/is_pointer.h>
#include <__type_traits/is_same.h>
#include <__type_traits/is_signed.h>
#include <__type_traits/is_volatile.h>
#include <cstdint>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

#if _LIBCPP_VECTORIZE_ALGORITHMS

_LIBCPP_BEGIN_NAMESPACE_STD

// Portable 4-lane (128-bit) SIMD sorting networks for std::__introsort's small
// base case on 32-bit arithmetic pointers (int32_t, uint32_t, float) with
// default ascending or descending comparators.
//
// Networks cover 8, 16, and 32 elements (2, 4, and 8 vector registers), so all
// kernels fit in registers without spills on 16- and 32-register ISAs. Partial
// lengths pad in registers via an overlapping tail load/store at keys + len - 4
// so kernels need no stack buffer. Each network is verified over all 2^N binary
// inputs (0-1 principle).
namespace __simd_sort_detail {

inline constexpr bool __has_ieee754_float =
    sizeof(float) == 4 && __FLT_MANT_DIG__ == 24 && __FLT_MAX_EXP__ == 128 && __FLT_HAS_INFINITY__;

// Canonicalize representation-identical 32-bit types (e.g. int, wchar_t,
// char32_t, 32-bit long) so they share one instantiation.
template <class _Tp>
using __canonical_t _LIBCPP_NODEBUG = __conditional_t<
    is_same<_Tp, float>::value && __has_ieee754_float,
    float,
    __conditional_t<__CHAR_BIT__ == 8 && is_integral<_Tp>::value && !is_same<_Tp, bool>::value && sizeof(_Tp) == 4,
                    __conditional_t<is_signed<_Tp>::value, int32_t, uint32_t>,
                    void>>;

// Enable only on 16+-register ISAs with native hardware min/max for the type.
template <class _Canon>
inline constexpr bool __is_supported_v =
#  if (defined(__aarch64__) && defined(__ARM_NEON)) || (defined(__x86_64__) && defined(__SSE4_1__))
    is_same<_Canon, int32_t>::value || is_same<_Canon, uint32_t>::value || is_same<_Canon, float>::value;
#  elif defined(__x86_64__) && defined(__SSE2__)
    is_same<_Canon, float>::value;
#  else
    false;
#  endif

_LIBCPP_DIAGNOSTIC_PUSH
_LIBCPP_CLANG_DIAGNOSTIC_IGNORED("-Wpsabi")

template <class _Tp, bool _Desc>
struct __net4 {
  using __vec _LIBCPP_NODEBUG = __simd_vector<_Tp, 4>;

  [[__nodiscard__]] _LIBCPP_ALWAYS_INLINE static __vec __load_u(const void* __ptr, size_t __off) noexcept {
    __vec __v;
    __builtin_memcpy(std::addressof(__v), static_cast<const char*>(__ptr) + __off * sizeof(_Tp), sizeof(__v));
    return __v;
  }

  _LIBCPP_ALWAYS_INLINE static void __store_u(void* __ptr, size_t __off, __vec __v) noexcept {
    __builtin_memcpy(static_cast<char*>(__ptr) + __off * sizeof(_Tp), std::addressof(__v), sizeof(__v));
  }

  [[__nodiscard__]] _LIBCPP_ALWAYS_INLINE static _Tp __pad_value() noexcept {
    if constexpr (is_same<_Tp, float>::value) {
#  if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
      return _Desc ? -__FLT_MAX__ : __FLT_MAX__;
#  else
      return _Desc ? -__builtin_huge_valf() : __builtin_huge_valf();
#  endif
    } else if constexpr (is_signed<_Tp>::value) {
      return _Desc ? static_cast<_Tp>(-2147483647 - 1) : static_cast<_Tp>(2147483647);
    } else {
      return _Desc ? _Tp(0) : static_cast<_Tp>(~_Tp(0));
    }
  }

  // Lane-wise compare-exchange preserving exact bit multisets (including -0.0 / +0.0).
  // On AArch64, __builtin_elementwise_minimum/maximum lowers to fmin/fmax with
  // IEEE-754 -0.0 < +0.0 ordering. On x86-64, ternary selection lowers to
  // minps/maxps with swapped operands, preserving both operands on equality.
  _LIBCPP_ALWAYS_INLINE static void __cas(__vec& __a, __vec& __b) noexcept {
#  if defined(__aarch64__) && __has_builtin(__builtin_elementwise_minimum) &&                                          \
      __has_builtin(__builtin_elementwise_maximum)
    if constexpr (is_floating_point<_Tp>::value) {
      if constexpr (_Desc) {
        auto __hi = __builtin_elementwise_maximum(__a, __b);
        auto __lo = __builtin_elementwise_minimum(__b, __a);
        __a       = __hi;
        __b       = __lo;
      } else {
        auto __lo = __builtin_elementwise_minimum(__a, __b);
        auto __hi = __builtin_elementwise_maximum(__b, __a);
        __a       = __lo;
        __b       = __hi;
      }
      return;
    }
#  endif
    auto __mask = _Desc ? (__b < __a) : (__a < __b);
    auto __lo   = __mask ? __a : __b;
    auto __hi   = __mask ? __b : __a;
    __a         = __lo;
    __b         = __hi;
  }

  // Barrel-shift helpers for partial tail vectors (1 <= __rem <= 3):
  // __shift_pad_in moves the last __rem lanes of an overlapping tail load into
  // lanes [0, __rem) and fills [__rem, 4) with __pad.
  [[__nodiscard__]] _LIBCPP_ALWAYS_INLINE static __vec __shift_pad_in(__vec __v, __vec __pad, size_t __rem) noexcept {
    const size_t __shift = 4 - __rem;
    if (__shift & 2)
      __v = __builtin_shufflevector(__v, __pad, 2, 3, 4, 5);
    if (__shift & 1)
      __v = __builtin_shufflevector(__v, __pad, 1, 2, 3, 4);
    return __v;
  }

  // __shift_join_out concatenates the last (4 - __rem) lanes of __a with the
  // first __rem lanes of __b for the overlapping tail store at keys + len - 4.
  [[__nodiscard__]] _LIBCPP_ALWAYS_INLINE static __vec __shift_join_out(__vec __a, __vec __b, size_t __rem) noexcept {
    if (__rem & 2) {
      __a = __builtin_shufflevector(__a, __b, 2, 3, 4, 5);
      __b = __builtin_shufflevector(__b, __b, 2, 3, 2, 3);
    }
    if (__rem & 1)
      __a = __builtin_shufflevector(__a, __b, 1, 2, 3, 4);
    return __a;
  }

  _LIBCPP_ALWAYS_INLINE static void __trn1(__vec& __a, __vec& __b) noexcept {
    auto __na = __builtin_shufflevector(__a, __b, 0, 4, 2, 6);
    auto __nb = __builtin_shufflevector(__a, __b, 1, 5, 3, 7);
    __a       = __na;
    __b       = __nb;
  }

  _LIBCPP_ALWAYS_INLINE static void __zip1(__vec& __a, __vec& __b) noexcept {
    auto __na = __builtin_shufflevector(__a, __b, 0, 4, 1, 5);
    auto __nb = __builtin_shufflevector(__a, __b, 2, 6, 3, 7);
    __a       = __na;
    __b       = __nb;
  }

  _LIBCPP_ALWAYS_INLINE static void __trn2(__vec& __a, __vec& __b) noexcept {
    auto __na = __builtin_shufflevector(__a, __b, 0, 1, 4, 5);
    auto __nb = __builtin_shufflevector(__a, __b, 2, 3, 6, 7);
    __a       = __na;
    __b       = __nb;
  }

  _LIBCPP_ALWAYS_INLINE static void __rev2(__vec& __a) noexcept { __a = __builtin_shufflevector(__a, __a, 1, 0, 3, 2); }

  template <int _Shift>
  _LIBCPP_ALWAYS_INLINE static void __ext(__vec& __a) noexcept {
    __a = __builtin_shufflevector(__a, __a, (0 + _Shift) % 4, (1 + _Shift) % 4, (2 + _Shift) % 4, (3 + _Shift) % 4);
  }

  _LIBCPP_ALWAYS_INLINE static void __shift_join_hi(__vec& __a, __vec& __b) noexcept {
    auto __na = __builtin_shufflevector(__a, __b, 3, 4, 5, 6);
    auto __nb = __builtin_shufflevector(__a, __b, 0, 1, 2, 7);
    __a       = __na;
    __b       = __nb;
  }

  // 8 elements in 2 x 4-lane vectors (6 vector CAS, 10 shuffles).
  _LIBCPP_ALWAYS_INLINE static void __sort8_regs(__vec& __v0, __vec& __v1) noexcept {
    __net4::__cas(__v0, __v1);
    __net4::__ext<3>(__v0);
    __net4::__cas(__v1, __v0);
    __net4::__trn2(__v1, __v0);
    __net4::__cas(__v0, __v1);
    __net4::__trn1(__v0, __v1);
    __net4::__cas(__v0, __v1);
    __net4::__ext<1>(__v0);
    __net4::__cas(__v1, __v0);
    __net4::__shift_join_hi(__v1, __v0);
    __net4::__cas(__v0, __v1);
    __net4::__zip1(__v0, __v1);
  }

  // 16 elements in 4 x 4-lane vectors (18 vector CAS, 18 shuffles).
  _LIBCPP_ALWAYS_INLINE static void __sort16_regs(__vec& __v0, __vec& __v1, __vec& __v2, __vec& __v3) noexcept {
    __net4::__cas(__v2, __v1);
    __net4::__cas(__v3, __v0);
    __net4::__cas(__v0, __v1);
    __net4::__cas(__v3, __v2);
    __net4::__cas(__v2, __v0);
    __net4::__ext<2>(__v0);
    __net4::__ext<2>(__v3);
    __net4::__cas(__v2, __v3);
    __net4::__cas(__v1, __v0);
    __net4::__zip1(__v0, __v2);
    __net4::__cas(__v1, __v3);
    __net4::__cas(__v0, __v2);
    __net4::__zip1(__v3, __v1);
    __net4::__cas(__v3, __v1);
    __net4::__ext<2>(__v1);
    __net4::__cas(__v0, __v1);
    __net4::__ext<2>(__v2);
    __net4::__ext<3>(__v0);
    __net4::__cas(__v3, __v2);
    __net4::__ext<3>(__v3);
    __net4::__cas(__v0, __v2);
    __net4::__cas(__v1, __v3);
    __net4::__cas(__v0, __v1);
    __net4::__cas(__v3, __v2);
    __net4::__zip1(__v3, __v2);
    __net4::__zip1(__v0, __v1);
    __net4::__cas(__v3, __v2);
    __net4::__zip1(__v3, __v2);
    __net4::__cas(__v0, __v1);
    __net4::__zip1(__v0, __v1);
  }

  // 32 elements in 8 x 4-lane vectors (51 vector CAS, 44 shuffles).
  _LIBCPP_ALWAYS_INLINE static void __sort32_regs(
      __vec& __v0, __vec& __v1, __vec& __v2, __vec& __v3, __vec& __v4, __vec& __v5, __vec& __v6, __vec& __v7) noexcept {
    // Phase 1: column sort across the 8 rows.
    __net4::__cas(__v0, __v3);
    __net4::__cas(__v5, __v6);
    __net4::__cas(__v7, __v4);
    __net4::__cas(__v2, __v1);
    __net4::__cas(__v3, __v4);
    __net4::__cas(__v1, __v6);
    __net4::__cas(__v0, __v2);
    __net4::__cas(__v3, __v1);
    __net4::__cas(__v4, __v6);
    __net4::__cas(__v7, __v5);
    __net4::__cas(__v2, __v5);
    __net4::__cas(__v1, __v5);
    __net4::__cas(__v0, __v7);
    __net4::__cas(__v3, __v7);
    __net4::__cas(__v1, __v4);
    __net4::__cas(__v2, __v7);
    __net4::__rev2(__v6);
    __net4::__cas(__v2, __v3);
    __net4::__cas(__v1, __v7);
    __net4::__rev2(__v1);
    __net4::__cas(__v5, __v4);
    __net4::__rev2(__v2);
    __net4::__cas(__v6, __v7);
    __net4::__cas(__v0, __v1);
    __net4::__cas(__v3, __v2);

    // Phase 2: 2-lane parity-alternating merge.
    __net4::__rev2(__v5);
    __net4::__cas(__v5, __v4);
    __net4::__cas(__v0, __v3);
    __net4::__cas(__v1, __v6);
    __net4::__cas(__v2, __v5);
    __net4::__trn1(__v0, __v3);
    __net4::__cas(__v6, __v5);
    __net4::__cas(__v0, __v3);
    __net4::__cas(__v1, __v2);
    __net4::__ext<2>(__v3);
    __net4::__cas(__v4, __v7);
    __net4::__trn1(__v4, __v7);
    __net4::__trn1(__v1, __v2);
    __net4::__trn1(__v6, __v5);
    __net4::__cas(__v6, __v5);
    __net4::__cas(__v7, __v4);
    __net4::__rev2(__v3);
    __net4::__ext<2>(__v5);
    __net4::__cas(__v1, __v2);
    __net4::__cas(__v1, __v3);

    // Phase 3: 4-lane merge and final row-major transpose.
    __net4::__rev2(__v2);
    __net4::__rev2(__v5);
    __net4::__ext<2>(__v4);
    __net4::__ext<2>(__v2);
    __net4::__rev2(__v4);
    __net4::__cas(__v0, __v2);
    __net4::__cas(__v5, __v7);
    __net4::__cas(__v4, __v6);
    __net4::__cas(__v0, __v1);
    __net4::__cas(__v6, __v7);
    __net4::__trn1(__v6, __v7);
    __net4::__cas(__v3, __v5);
    __net4::__cas(__v2, __v4);
    __net4::__cas(__v4, __v5);
    __net4::__cas(__v2, __v3);
    __net4::__cas(__v6, __v7);
    __net4::__trn1(__v0, __v1);
    __net4::__trn1(__v2, __v3);
    __net4::__trn1(__v4, __v5);
    __net4::__cas(__v4, __v5);
    __net4::__cas(__v2, __v3);
    __net4::__trn2(__v6, __v7);
    __net4::__trn2(__v2, __v3);
    __net4::__cas(__v0, __v1);
    __net4::__trn2(__v4, __v5);
    __net4::__trn2(__v0, __v1);
    __net4::__cas(__v2, __v3);
    __net4::__cas(__v0, __v1);
    __net4::__trn1(__v2, __v3);
    __net4::__trn1(__v0, __v1);
    __net4::__cas(__v6, __v7);
    __net4::__cas(__v4, __v5);
    __net4::__trn1(__v4, __v5);
    __net4::__trn1(__v6, __v7);
  }

  // Out-of-line kernel taking (void*, size_t) so vector ABI never crosses TU
  // boundaries and each sorting network is emitted once per canonical type.
  // Precondition: (_KRows / 2) * 4 < __len <= _KRows * 4.
  template <size_t _KRows>
  _LIBCPP_NOINLINE static void __sort_rows(void* __keys, size_t __len) noexcept {
    constexpr size_t __lanes     = 4;
    constexpr size_t __half_rows = _KRows / 2;
    const auto __pad             = static_cast<__vec>(__net4::__pad_value());
    const size_t __num_full      = __len >> 2;
    const size_t __rem           = __len & 3;

    // Load the guaranteed first half, then fill remaining rows with full
    // vectors, the padded overlapping tail vector, and extreme pad vectors.
    __vec __vecs[_KRows];
    for (size_t __row = 0; __row < __half_rows; ++__row)
      __vecs[__row] = __net4::__load_u(__keys, __row * __lanes);

    const auto __tail = __rem ? __net4::__shift_pad_in(__net4::__load_u(__keys, __len - __lanes), __pad, __rem) : __pad;
    __vecs[__half_rows] = (__half_rows < __num_full) ? __net4::__load_u(__keys, __half_rows * __lanes) : __tail;
    for (size_t __row = __half_rows + 1; __row < _KRows; ++__row) {
      if (__row < __num_full)
        __vecs[__row] = __net4::__load_u(__keys, __row * __lanes);
      else
        __vecs[__row] = (__row == __num_full) ? __tail : __pad;
    }

    if constexpr (_KRows == 2) {
      __net4::__sort8_regs(__vecs[0], __vecs[1]);
    } else if constexpr (_KRows == 4) {
      __net4::__sort16_regs(__vecs[0], __vecs[1], __vecs[2], __vecs[3]);
    } else {
      __net4::__sort32_regs(__vecs[0], __vecs[1], __vecs[2], __vecs[3], __vecs[4], __vecs[5], __vecs[6], __vecs[7]);
    }

    for (size_t __row = 0; __row < __half_rows; ++__row)
      __net4::__store_u(__keys, __row * __lanes, __vecs[__row]);
    for (size_t __row = __half_rows; __row < _KRows; ++__row) {
      if (__row < __num_full)
        __net4::__store_u(__keys, __row * __lanes, __vecs[__row]);
    }
    if (__rem) {
      auto __prev = __vecs[__half_rows - 1];
      auto __curr = __vecs[__half_rows];
      for (size_t __row = __half_rows + 1; __row < _KRows; ++__row) {
        if (__row == __num_full) {
          __prev = __vecs[__row - 1];
          __curr = __vecs[__row];
        }
      }
      __net4::__store_u(__keys, __len - __lanes, __net4::__shift_join_out(__prev, __curr, __rem));
    }
  }
};

_LIBCPP_DIAGNOSTIC_POP

} // namespace __simd_sort_detail

template <class _Compare, class _Iter, bool = is_pointer<_Iter>::value>
struct __simd_sort_max_len_impl {
  static constexpr size_t __value = 0;
};

template <class _Compare, class _Tp>
struct __simd_sort_max_len_impl<_Compare, _Tp*, true> {
  using _Canon _LIBCPP_NODEBUG = __simd_sort_detail::__canonical_t<_Tp>;
  static constexpr bool __valid =
      !is_const<_Tp>::value && !is_volatile<_Tp>::value && __simd_sort_detail::__is_supported_v<_Canon> &&
      (__desugars_to_v<__less_tag, _Compare, _Tp, _Tp> || __desugars_to_v<__greater_tag, _Compare, _Tp, _Tp>);
  static constexpr size_t __value = __valid ? 32 : 0;
};

template <class _Compare, class _Iter>
inline constexpr size_t __simd_sort_max_len = __simd_sort_max_len_impl<_Compare, _Iter>::__value;

// Precondition: 6 <= __len <= __simd_sort_max_len<_Compare, _Tp*>.
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void __simd_sort_small(_Tp* __keys, size_t __len) noexcept {
  using _Net = __simd_sort_detail::__net4<__simd_sort_detail::__canonical_t<_Tp>, _Desc>;
  if (__len <= 8)
    _Net::template __sort_rows<2>(__keys, __len);
  else if (__len <= 16)
    _Net::template __sort_rows<4>(__keys, __len);
  else
    _Net::template __sort_rows<8>(__keys, __len);
}

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_VECTORIZE_ALGORITHMS

_LIBCPP_POP_MACROS

#endif // _LIBCPP___ALGORITHM_SIMD_SORT_H
