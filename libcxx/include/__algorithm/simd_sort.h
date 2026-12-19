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
#include <__type_traits/make_unsigned.h>
#include <climits>
#include <cstdint>

#if !defined(_LIBCPP_HAS_NO_PRAGMA_SYSTEM_HEADER)
#  pragma GCC system_header
#endif

_LIBCPP_PUSH_MACROS
#include <__undef_macros>

#if _LIBCPP_VECTORIZE_ALGORITHMS

_LIBCPP_BEGIN_NAMESPACE_STD

namespace __simd_sort_detail {

// Canonicalize supported arithmetic types to fixed-width primitives so that
// representation-identical types (e.g. long/long long, int/wchar_t) share one
// compiled instantiation and __ext_vector_type__ is only formed on standard types.
inline constexpr bool __has_ieee754_float =
    sizeof(float) == 4 && __FLT_MANT_DIG__ == 24 && __FLT_MAX_EXP__ == 128 && __FLT_HAS_INFINITY__;
inline constexpr bool __has_ieee754_double =
    sizeof(double) == 8 && __DBL_MANT_DIG__ == 53 && __DBL_MAX_EXP__ == 1024 && __DBL_HAS_INFINITY__;

template <class _Tp>
struct __canonical {
  using type _LIBCPP_NODEBUG = __conditional_t<
      is_same<_Tp, float>::value && __has_ieee754_float,
      float,
      __conditional_t<
          is_same<_Tp, double>::value && __has_ieee754_double,
          double,
          __conditional_t< CHAR_BIT == 8 && is_integral<_Tp>::value && !is_same<_Tp, bool>::value && sizeof(_Tp) == 2,
                           __conditional_t<is_signed<_Tp>::value, int16_t, uint16_t>,
                           __conditional_t< CHAR_BIT == 8 && is_integral<_Tp>::value && !is_same<_Tp, bool>::value &&
                                                sizeof(_Tp) == 4,
                                            __conditional_t<is_signed<_Tp>::value, int32_t, uint32_t>,
                                            __conditional_t< CHAR_BIT == 8 && is_integral<_Tp>::value &&
                                                                 !is_same<_Tp, bool>::value && sizeof(_Tp) == 8,
                                                             __conditional_t<is_signed<_Tp>::value, int64_t, uint64_t>,
                                                             void>>>>>;
};

template <class _Tp>
using __canonical_t _LIBCPP_NODEBUG = typename __canonical<_Tp>::type;

// Target-specific lane width and maximum row count kept in vector registers
// without register spills (max 16 rows on 32-register ISAs, max 8 on 16-register ISAs).
template <class _Canon>
struct __config {
  static constexpr size_t __lanes    = 0;
  static constexpr size_t __max_rows = 0;
};

#  if defined(__aarch64__) && defined(__ARM_NEON)
template <>
struct __config<int16_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<uint16_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<int32_t> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 16;
};
template <>
struct __config<uint32_t> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 16;
};
template <>
struct __config<float> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 16;
};
template <>
struct __config<int64_t> {
  static constexpr size_t __lanes    = 2;
  static constexpr size_t __max_rows = 16;
};
template <>
struct __config<uint64_t> {
  static constexpr size_t __lanes    = 2;
  static constexpr size_t __max_rows = 16;
};
template <>
struct __config<double> {
  static constexpr size_t __lanes    = 2;
  static constexpr size_t __max_rows = 16;
};
#  elif defined(__AVX512VL__) && defined(__AVX512F__) && defined(__AVX2__)
template <>
struct __config<int16_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<uint16_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<int32_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<uint32_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<float> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<int64_t> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 16;
};
template <>
struct __config<uint64_t> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 16;
};
template <>
struct __config<double> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 16;
};
#  elif defined(__AVX2__)
template <>
struct __config<int16_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<uint16_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<int32_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<uint32_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<float> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<int64_t> {
  static constexpr size_t __lanes    = 2;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<double> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 8;
};
#  elif defined(__SSE4_1__)
template <>
struct __config<int16_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<uint16_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<int32_t> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<uint32_t> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<float> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<double> {
  static constexpr size_t __lanes    = 2;
  static constexpr size_t __max_rows = 8;
};
#  elif defined(__SSE2__)
template <>
struct __config<int16_t> {
  static constexpr size_t __lanes    = 8;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<float> {
  static constexpr size_t __lanes    = 4;
  static constexpr size_t __max_rows = 8;
};
template <>
struct __config<double> {
  static constexpr size_t __lanes    = 2;
  static constexpr size_t __max_rows = 8;
};
#  endif

_LIBCPP_DIAGNOSTIC_PUSH
_LIBCPP_CLANG_DIAGNOSTIC_IGNORED("-Wpsabi")

template <class _Tp, size_t _Np>
[[__nodiscard__]] _LIBCPP_ALWAYS_INLINE __simd_vector<_Tp, _Np> __load_u(const void* __ptr, size_t __off) noexcept {
  __simd_vector<_Tp, _Np> __v;
  __builtin_memcpy(std::addressof(__v), static_cast<const char*>(__ptr) + __off * sizeof(_Tp), sizeof(__v));
  return __v;
}

template <class _Tp, size_t _Np>
_LIBCPP_ALWAYS_INLINE void __store_u(void* __ptr, size_t __off, __simd_vector<_Tp, _Np> __v) noexcept {
  __builtin_memcpy(static_cast<char*>(__ptr) + __off * sizeof(_Tp), std::addressof(__v), sizeof(__v));
}

// Lane-wise compare-exchange preserving exact bit multisets (including -0.0 / +0.0).
// On AArch64, __builtin_elementwise_minimum/maximum lowers to 2-instruction fmin/fmax
// and has LLVM IR semantics guaranteeing -0.0 < +0.0 deterministically.
// On x86-64, ternary selection lowers to minps/maxps (minpd/maxpd) with swapped operands.
template <bool _Desc, class _Tp, size_t _Np>
_LIBCPP_ALWAYS_INLINE void __cas(__simd_vector<_Tp, _Np>& __a, __simd_vector<_Tp, _Np>& __b) noexcept {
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
  auto __m  = _Desc ? (__b < __a) : (__a < __b);
  auto __lo = __m ? __a : __b;
  auto __hi = __m ? __b : __a;
  __a       = __lo;
  __b       = __hi;
}

template <bool _Desc, class _Tp>
[[__nodiscard__]] _LIBCPP_ALWAYS_INLINE _Tp __pad_value() noexcept {
  if constexpr (is_same<_Tp, float>::value) {
#  if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
    return _Desc ? -__FLT_MAX__ : __FLT_MAX__;
#  else
    return _Desc ? -__builtin_huge_valf() : __builtin_huge_valf();
#  endif
  } else if constexpr (is_same<_Tp, double>::value) {
#  if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
    return _Desc ? -__DBL_MAX__ : __DBL_MAX__;
#  else
    return _Desc ? -__builtin_huge_val() : __builtin_huge_val();
#  endif
  } else if constexpr (is_signed<_Tp>::value) {
    using _Unsigned         = __make_unsigned_t<_Tp>;
    constexpr _Tp __max_val = static_cast<_Tp>((_Unsigned(1) << (sizeof(_Tp) * 8 - 1)) - _Unsigned(1));
    return _Desc ? static_cast<_Tp>(-__max_val - _Tp(1)) : __max_val;
  } else {
    return _Desc ? _Tp(0) : static_cast<_Tp>(~_Tp(0));
  }
}

// ============================================================================
// 2-lane vector sorting networks (N <= 8, 16, 32)
// ============================================================================
namespace __w2 {

using __simd_sort_detail::__cas;

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __trn(__simd_vector<_Tp, 2>& __a, __simd_vector<_Tp, 2>& __b) noexcept {
  auto __na = __builtin_shufflevector(__a, __b, 0, 2);
  auto __nb = __builtin_shufflevector(__a, __b, 1, 3);
  __a       = __na;
  __b       = __nb;
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __rev2(__simd_vector<_Tp, 2>& __a) noexcept {
  __a = __builtin_shufflevector(__a, __a, 1, 0);
}

// 8 elements in 4 x 2-lane vectors (10 vector CAS, 10 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void
__sort8_regs(__simd_vector<_Tp, 2>& __v0,
             __simd_vector<_Tp, 2>& __v1,
             __simd_vector<_Tp, 2>& __v2,
             __simd_vector<_Tp, 2>& __v3) noexcept {
  // clang-format off
  __w2::__cas<_Desc>(__v0, __v2); __w2::__cas<_Desc>(__v1, __v3); __w2::__cas<_Desc>(__v0, __v1); __w2::__cas<_Desc>(__v2, __v3);
  __w2::__cas<_Desc>(__v2, __v1); __w2::__rev2(__v2); __w2::__rev2(__v3);
  __w2::__cas<_Desc>(__v0, __v2); __w2::__cas<_Desc>(__v1, __v3); __w2::__cas<_Desc>(__v1, __v2);
  __w2::__trn(__v0, __v1); __w2::__trn(__v2, __v3);
  __w2::__cas<_Desc>(__v0, __v1); __w2::__cas<_Desc>(__v2, __v3);
  __w2::__trn(__v0, __v1); __w2::__trn(__v2, __v3);
  // clang-format on
}

// 16 elements in 8 x 2-lane vectors (32 vector CAS, 20 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void __sort16_regs(
    __simd_vector<_Tp, 2>& __v0,
    __simd_vector<_Tp, 2>& __v1,
    __simd_vector<_Tp, 2>& __v2,
    __simd_vector<_Tp, 2>& __v3,
    __simd_vector<_Tp, 2>& __v4,
    __simd_vector<_Tp, 2>& __v5,
    __simd_vector<_Tp, 2>& __v6,
    __simd_vector<_Tp, 2>& __v7) noexcept {
  // clang-format off
  __w2::__cas<_Desc>(__v0, __v1); __w2::__cas<_Desc>(__v4, __v5); __w2::__cas<_Desc>(__v2, __v3); __w2::__cas<_Desc>(__v6, __v7);
  __w2::__cas<_Desc>(__v0, __v2); __w2::__cas<_Desc>(__v4, __v6); __w2::__cas<_Desc>(__v1, __v3); __w2::__cas<_Desc>(__v5, __v7);
  __w2::__cas<_Desc>(__v0, __v4); __w2::__cas<_Desc>(__v1, __v5); __w2::__cas<_Desc>(__v2, __v6); __w2::__cas<_Desc>(__v3, __v7);
  __w2::__cas<_Desc>(__v1, __v2); __w2::__cas<_Desc>(__v5, __v6); __w2::__cas<_Desc>(__v4, __v2); __w2::__cas<_Desc>(__v5, __v3);
  __w2::__cas<_Desc>(__v4, __v1); __w2::__cas<_Desc>(__v5, __v2); __w2::__cas<_Desc>(__v6, __v3);
  __w2::__rev2(__v4); __w2::__rev2(__v5); __w2::__rev2(__v6); __w2::__rev2(__v7);
  __w2::__cas<_Desc>(__v0, __v4); __w2::__cas<_Desc>(__v1, __v5); __w2::__cas<_Desc>(__v2, __v6); __w2::__cas<_Desc>(__v3, __v7);
  __w2::__cas<_Desc>(__v2, __v4); __w2::__cas<_Desc>(__v3, __v5); __w2::__cas<_Desc>(__v1, __v2); __w2::__cas<_Desc>(__v3, __v4);
  __w2::__cas<_Desc>(__v5, __v6);
  __w2::__trn(__v0, __v1); __w2::__trn(__v2, __v3); __w2::__trn(__v4, __v5); __w2::__trn(__v6, __v7);
  __w2::__cas<_Desc>(__v0, __v1); __w2::__cas<_Desc>(__v2, __v3); __w2::__cas<_Desc>(__v4, __v5); __w2::__cas<_Desc>(__v6, __v7);
  __w2::__trn(__v0, __v1); __w2::__trn(__v2, __v3); __w2::__trn(__v4, __v5); __w2::__trn(__v6, __v7);
  // clang-format on
}

// 32 elements in 16 x 2-lane vectors (93 vector CAS, 40 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void __sort32_regs(
    __simd_vector<_Tp, 2>& __v0,
    __simd_vector<_Tp, 2>& __v1,
    __simd_vector<_Tp, 2>& __v2,
    __simd_vector<_Tp, 2>& __v3,
    __simd_vector<_Tp, 2>& __v4,
    __simd_vector<_Tp, 2>& __v5,
    __simd_vector<_Tp, 2>& __v6,
    __simd_vector<_Tp, 2>& __v7,
    __simd_vector<_Tp, 2>& __v8,
    __simd_vector<_Tp, 2>& __v9,
    __simd_vector<_Tp, 2>& __va,
    __simd_vector<_Tp, 2>& __vb,
    __simd_vector<_Tp, 2>& __vc,
    __simd_vector<_Tp, 2>& __vd,
    __simd_vector<_Tp, 2>& __ve,
    __simd_vector<_Tp, 2>& __vf) noexcept {
  // clang-format off
  __w2::__cas<_Desc>(__v0, __ve); __w2::__cas<_Desc>(__v8, __v6); __w2::__cas<_Desc>(__v1, __vf); __w2::__cas<_Desc>(__v9, __v7);
  __w2::__cas<_Desc>(__v2, __v4); __w2::__cas<_Desc>(__va, __v3); __w2::__cas<_Desc>(__vb, __vd); __w2::__cas<_Desc>(__vc, __v5);
  __w2::__cas<_Desc>(__v0, __va); __w2::__cas<_Desc>(__v8, __vb); __w2::__cas<_Desc>(__v1, __vc); __w2::__cas<_Desc>(__v9, __v2);
  __w2::__cas<_Desc>(__v3, __ve); __w2::__cas<_Desc>(__v4, __v7); __w2::__cas<_Desc>(__v5, __vf); __w2::__cas<_Desc>(__vd, __v6);
  __w2::__cas<_Desc>(__v0, __v8); __w2::__cas<_Desc>(__v1, __v9); __w2::__cas<_Desc>(__v2, __va); __w2::__cas<_Desc>(__v3, __v4);
  __w2::__cas<_Desc>(__vb, __vc); __w2::__cas<_Desc>(__v5, __vd); __w2::__cas<_Desc>(__v6, __ve); __w2::__cas<_Desc>(__v7, __vf);
  __w2::__cas<_Desc>(__v0, __v1); __w2::__cas<_Desc>(__v8, __v9); __w2::__cas<_Desc>(__v2, __v5); __w2::__cas<_Desc>(__va, __vd);
  __w2::__cas<_Desc>(__v3, __vb); __w2::__cas<_Desc>(__v4, __vc); __w2::__cas<_Desc>(__v6, __v7); __w2::__cas<_Desc>(__ve, __vf);
  __w2::__cas<_Desc>(__v8, __v1); __w2::__cas<_Desc>(__v9, __v6); __w2::__cas<_Desc>(__v2, __v3); __w2::__cas<_Desc>(__va, __vb);
  __w2::__cas<_Desc>(__v4, __v5); __w2::__cas<_Desc>(__vc, __vd); __w2::__cas<_Desc>(__ve, __v7); __w2::__cas<_Desc>(__v8, __v2);
  __w2::__cas<_Desc>(__v1, __v3); __w2::__cas<_Desc>(__va, __v4); __w2::__cas<_Desc>(__vb, __v5); __w2::__cas<_Desc>(__vc, __ve);
  __w2::__cas<_Desc>(__vd, __v7); __w2::__cas<_Desc>(__v1, __v2); __w2::__cas<_Desc>(__v9, __v3); __w2::__cas<_Desc>(__vc, __v6);
  __w2::__cas<_Desc>(__vd, __ve); __w2::__cas<_Desc>(__v9, __va); __w2::__cas<_Desc>(__v3, __v4); __w2::__cas<_Desc>(__vb, __vc);
  __w2::__cas<_Desc>(__v5, __v6); __w2::__cas<_Desc>(__v9, __v2); __w2::__cas<_Desc>(__va, __v3); __w2::__cas<_Desc>(__vb, __v4);
  __w2::__cas<_Desc>(__vc, __v5); __w2::__cas<_Desc>(__vd, __v6); __w2::__cas<_Desc>(__v3, __vb); __w2::__cas<_Desc>(__v4, __vc);
  __w2::__rev2(__v8); __w2::__rev2(__v9); __w2::__rev2(__va); __w2::__rev2(__vb);
  __w2::__rev2(__vc); __w2::__rev2(__vd); __w2::__rev2(__ve); __w2::__rev2(__vf);
  __w2::__cas<_Desc>(__v0, __v8); __w2::__cas<_Desc>(__v1, __v9); __w2::__cas<_Desc>(__v2, __va); __w2::__cas<_Desc>(__v3, __vb);
  __w2::__cas<_Desc>(__v4, __vc); __w2::__cas<_Desc>(__v5, __vd); __w2::__cas<_Desc>(__v6, __ve); __w2::__cas<_Desc>(__v7, __vf);
  __w2::__cas<_Desc>(__v4, __v8); __w2::__cas<_Desc>(__v5, __v9); __w2::__cas<_Desc>(__v6, __va); __w2::__cas<_Desc>(__v7, __vb);
  __w2::__cas<_Desc>(__v2, __v4); __w2::__cas<_Desc>(__v3, __v5); __w2::__cas<_Desc>(__v6, __v8); __w2::__cas<_Desc>(__v7, __v9);
  __w2::__cas<_Desc>(__va, __vc); __w2::__cas<_Desc>(__vb, __vd); __w2::__cas<_Desc>(__v1, __v2); __w2::__cas<_Desc>(__v3, __v4);
  __w2::__cas<_Desc>(__v5, __v6); __w2::__cas<_Desc>(__v7, __v8); __w2::__cas<_Desc>(__v9, __va); __w2::__cas<_Desc>(__vb, __vc);
  __w2::__cas<_Desc>(__vd, __ve);
  __w2::__trn(__v0, __v1); __w2::__trn(__v2, __v3); __w2::__trn(__v4, __v5); __w2::__trn(__v6, __v7);
  __w2::__trn(__v8, __v9); __w2::__trn(__va, __vb); __w2::__trn(__vc, __vd); __w2::__trn(__ve, __vf);
  __w2::__cas<_Desc>(__v0, __v1); __w2::__cas<_Desc>(__v2, __v3); __w2::__cas<_Desc>(__v4, __v5); __w2::__cas<_Desc>(__v6, __v7);
  __w2::__cas<_Desc>(__v8, __v9); __w2::__cas<_Desc>(__va, __vb); __w2::__cas<_Desc>(__vc, __vd); __w2::__cas<_Desc>(__ve, __vf);
  __w2::__trn(__v0, __v1); __w2::__trn(__v2, __v3); __w2::__trn(__v4, __v5); __w2::__trn(__v6, __v7);
  __w2::__trn(__v8, __v9); __w2::__trn(__va, __vb); __w2::__trn(__vc, __vd); __w2::__trn(__ve, __vf);
  // clang-format on
}

template <size_t _KRows, bool _Desc, class _Tp>
_LIBCPP_NOINLINE inline void __sort_rows(void* __keys, size_t __len) noexcept {
  constexpr size_t __kL    = 2;
  constexpr size_t __khalf = _KRows / 2;
  const auto __kpad        = static_cast<__simd_vector<_Tp, __kL>>(__simd_sort_detail::__pad_value<_Desc, _Tp>());
  const size_t __full      = __len >> 1;
  const size_t __rem       = __len & 1;

  __simd_vector<_Tp, __kL> __v[_KRows];
  for (size_t __r = 0; __r < __khalf; ++__r)
    __v[__r] = __simd_sort_detail::__load_u<_Tp, __kL>(__keys, __r * __kL);
  const auto __vpart =
      __rem ? __builtin_shufflevector(__simd_sort_detail::__load_u<_Tp, __kL>(__keys, __len - __kL), __kpad, 1, 2)
            : __kpad;
  __v[__khalf] = (__khalf < __full) ? __simd_sort_detail::__load_u<_Tp, __kL>(__keys, __khalf * __kL) : __vpart;
  for (size_t __r = __khalf + 1; __r < _KRows; ++__r) {
    if (__r < __full)
      __v[__r] = __simd_sort_detail::__load_u<_Tp, __kL>(__keys, __r * __kL);
    else
      __v[__r] = (__r == __full) ? __vpart : __kpad;
  }

  if constexpr (_KRows == 4) {
    __w2::__sort8_regs<_Desc>(__v[0], __v[1], __v[2], __v[3]);
  } else if constexpr (_KRows == 8) {
    __w2::__sort16_regs<_Desc>(__v[0], __v[1], __v[2], __v[3], __v[4], __v[5], __v[6], __v[7]);
  } else {
    __w2::__sort32_regs<_Desc>(
        __v[0],
        __v[1],
        __v[2],
        __v[3],
        __v[4],
        __v[5],
        __v[6],
        __v[7],
        __v[8],
        __v[9],
        __v[10],
        __v[11],
        __v[12],
        __v[13],
        __v[14],
        __v[15]);
  }

  for (size_t __r = 0; __r < __khalf; ++__r)
    __simd_sort_detail::__store_u<_Tp, __kL>(__keys, __r * __kL, __v[__r]);
  for (size_t __r = __khalf; __r < _KRows; ++__r) {
    if (__r < __full)
      __simd_sort_detail::__store_u<_Tp, __kL>(__keys, __r * __kL, __v[__r]);
  }
  if (__rem) {
    auto __vp = __v[__khalf - 1];
    auto __vc = __v[__khalf];
    for (size_t __r = __khalf + 1; __r < _KRows; ++__r) {
      if (__r == __full) {
        __vp = __v[__r - 1];
        __vc = __v[__r];
      }
    }
    __simd_sort_detail::__store_u<_Tp, __kL>(__keys, __len - __kL, __builtin_shufflevector(__vp, __vc, 1, 2));
  }
}

} // namespace __w2

// ============================================================================
// 4-lane vector sorting networks (N <= 8, 16, 32, 64)
// ============================================================================
namespace __w4 {

using __simd_sort_detail::__cas;

template <class _Tp>
[[__nodiscard__]] _LIBCPP_ALWAYS_INLINE __simd_vector<_Tp, 4>
__shift_pad_in(__simd_vector<_Tp, 4> __v, __simd_vector<_Tp, 4> __pad, size_t __rem) noexcept {
  const size_t __s = 4 - __rem;
  if (__s & 2)
    __v = __builtin_shufflevector(__v, __pad, 2, 3, 4, 5);
  if (__s & 1)
    __v = __builtin_shufflevector(__v, __pad, 1, 2, 3, 4);
  return __v;
}

template <class _Tp>
[[__nodiscard__]] _LIBCPP_ALWAYS_INLINE __simd_vector<_Tp, 4>
__shift_join_out(__simd_vector<_Tp, 4> __a, __simd_vector<_Tp, 4> __b, size_t __rem) noexcept {
  if (__rem & 2) {
    __a = __builtin_shufflevector(__a, __b, 2, 3, 4, 5);
    __b = __builtin_shufflevector(__b, __b, 2, 3, 2, 3);
  }
  if (__rem & 1)
    __a = __builtin_shufflevector(__a, __b, 1, 2, 3, 4);
  return __a;
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __trn1(__simd_vector<_Tp, 4>& __a, __simd_vector<_Tp, 4>& __b) noexcept {
  auto __na = __builtin_shufflevector(__a, __b, 0, 4, 2, 6);
  auto __nb = __builtin_shufflevector(__a, __b, 1, 5, 3, 7);
  __a       = __na;
  __b       = __nb;
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __zip1(__simd_vector<_Tp, 4>& __a, __simd_vector<_Tp, 4>& __b) noexcept {
  auto __na = __builtin_shufflevector(__a, __b, 0, 4, 1, 5);
  auto __nb = __builtin_shufflevector(__a, __b, 2, 6, 3, 7);
  __a       = __na;
  __b       = __nb;
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __trn2(__simd_vector<_Tp, 4>& __a, __simd_vector<_Tp, 4>& __b) noexcept {
  auto __na = __builtin_shufflevector(__a, __b, 0, 1, 4, 5);
  auto __nb = __builtin_shufflevector(__a, __b, 2, 3, 6, 7);
  __a       = __na;
  __b       = __nb;
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __rev2(__simd_vector<_Tp, 4>& __a) noexcept {
  __a = __builtin_shufflevector(__a, __a, 1, 0, 3, 2);
}

template <int _Shift, class _Tp>
_LIBCPP_ALWAYS_INLINE void __ext(__simd_vector<_Tp, 4>& __a) noexcept {
  __a = __builtin_shufflevector(__a, __a, (0 + _Shift) % 4, (1 + _Shift) % 4, (2 + _Shift) % 4, (3 + _Shift) % 4);
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __shift_join_hi(__simd_vector<_Tp, 4>& __a, __simd_vector<_Tp, 4>& __b) noexcept {
  auto __na = __builtin_shufflevector(__a, __b, 3, 4, 5, 6);
  auto __nb = __builtin_shufflevector(__a, __b, 0, 1, 2, 7);
  __a       = __na;
  __b       = __nb;
}

// 8 elements in 2 x 4-lane vectors (6 vector CAS, 10 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void __sort8_regs(__simd_vector<_Tp, 4>& __v0, __simd_vector<_Tp, 4>& __v1) noexcept {
  // clang-format off
  __w4::__cas<_Desc>(__v0, __v1); __w4::__ext<3>(__v0); __w4::__cas<_Desc>(__v1, __v0); __w4::__trn2(__v1, __v0);
  __w4::__cas<_Desc>(__v0, __v1); __w4::__trn1(__v0, __v1); __w4::__cas<_Desc>(__v0, __v1); __w4::__ext<1>(__v0);
  __w4::__cas<_Desc>(__v1, __v0); __w4::__shift_join_hi(__v1, __v0); __w4::__cas<_Desc>(__v0, __v1); __w4::__zip1(__v0, __v1);
  // clang-format on
}

// 16 elements in 4 x 4-lane vectors (18 vector CAS, 18 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void
__sort16_regs(__simd_vector<_Tp, 4>& __v0,
              __simd_vector<_Tp, 4>& __v1,
              __simd_vector<_Tp, 4>& __v2,
              __simd_vector<_Tp, 4>& __v3) noexcept {
  // clang-format off
  __w4::__cas<_Desc>(__v2, __v1); __w4::__cas<_Desc>(__v3, __v0); __w4::__cas<_Desc>(__v0, __v1); __w4::__cas<_Desc>(__v3, __v2);
  __w4::__cas<_Desc>(__v2, __v0); __w4::__ext<2>(__v0); __w4::__ext<2>(__v3); __w4::__cas<_Desc>(__v2, __v3);
  __w4::__cas<_Desc>(__v1, __v0); __w4::__zip1(__v0, __v2); __w4::__cas<_Desc>(__v1, __v3); __w4::__cas<_Desc>(__v0, __v2);
  __w4::__zip1(__v3, __v1); __w4::__cas<_Desc>(__v3, __v1); __w4::__ext<2>(__v1); __w4::__cas<_Desc>(__v0, __v1);
  __w4::__ext<2>(__v2); __w4::__ext<3>(__v0); __w4::__cas<_Desc>(__v3, __v2); __w4::__ext<3>(__v3);
  __w4::__cas<_Desc>(__v0, __v2); __w4::__cas<_Desc>(__v1, __v3); __w4::__cas<_Desc>(__v0, __v1); __w4::__cas<_Desc>(__v3, __v2);
  __w4::__zip1(__v3, __v2); __w4::__zip1(__v0, __v1); __w4::__cas<_Desc>(__v3, __v2); __w4::__zip1(__v3, __v2);
  __w4::__cas<_Desc>(__v0, __v1); __w4::__zip1(__v0, __v1);
  // clang-format on
}

// 32 elements in 8 x 4-lane vectors (51 vector CAS, 44 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void __sort32_regs(
    __simd_vector<_Tp, 4>& __v0,
    __simd_vector<_Tp, 4>& __v1,
    __simd_vector<_Tp, 4>& __v2,
    __simd_vector<_Tp, 4>& __v3,
    __simd_vector<_Tp, 4>& __v4,
    __simd_vector<_Tp, 4>& __v5,
    __simd_vector<_Tp, 4>& __v6,
    __simd_vector<_Tp, 4>& __v7) noexcept {
  // clang-format off
  __w4::__cas<_Desc>(__v0, __v3); __w4::__cas<_Desc>(__v5, __v6); __w4::__cas<_Desc>(__v7, __v4); __w4::__cas<_Desc>(__v2, __v1);
  __w4::__cas<_Desc>(__v3, __v4); __w4::__cas<_Desc>(__v1, __v6); __w4::__cas<_Desc>(__v0, __v2); __w4::__cas<_Desc>(__v3, __v1);
  __w4::__cas<_Desc>(__v4, __v6); __w4::__cas<_Desc>(__v7, __v5); __w4::__cas<_Desc>(__v2, __v5); __w4::__cas<_Desc>(__v1, __v5);
  __w4::__cas<_Desc>(__v0, __v7); __w4::__cas<_Desc>(__v3, __v7); __w4::__cas<_Desc>(__v1, __v4); __w4::__cas<_Desc>(__v2, __v7);
  __w4::__rev2(__v6); __w4::__cas<_Desc>(__v2, __v3); __w4::__cas<_Desc>(__v1, __v7); __w4::__rev2(__v1);
  __w4::__cas<_Desc>(__v5, __v4); __w4::__rev2(__v2); __w4::__cas<_Desc>(__v6, __v7); __w4::__cas<_Desc>(__v0, __v1); __w4::__cas<_Desc>(__v3, __v2);
  __w4::__rev2(__v5); __w4::__cas<_Desc>(__v5, __v4); __w4::__cas<_Desc>(__v0, __v3); __w4::__cas<_Desc>(__v1, __v6); __w4::__cas<_Desc>(__v2, __v5);
  __w4::__trn1(__v0, __v3); __w4::__cas<_Desc>(__v6, __v5); __w4::__cas<_Desc>(__v0, __v3); __w4::__cas<_Desc>(__v1, __v2);
  __w4::__ext<2>(__v3); __w4::__cas<_Desc>(__v4, __v7);
  __w4::__trn1(__v4, __v7); __w4::__trn1(__v1, __v2); __w4::__trn1(__v6, __v5);
  __w4::__cas<_Desc>(__v6, __v5); __w4::__cas<_Desc>(__v7, __v4); __w4::__rev2(__v3); __w4::__ext<2>(__v5);
  __w4::__cas<_Desc>(__v1, __v2); __w4::__cas<_Desc>(__v1, __v3);
  __w4::__rev2(__v2); __w4::__rev2(__v5); __w4::__ext<2>(__v4); __w4::__ext<2>(__v2); __w4::__rev2(__v4);
  __w4::__cas<_Desc>(__v0, __v2); __w4::__cas<_Desc>(__v5, __v7); __w4::__cas<_Desc>(__v4, __v6); __w4::__cas<_Desc>(__v0, __v1);
  __w4::__cas<_Desc>(__v6, __v7); __w4::__trn1(__v6, __v7);
  __w4::__cas<_Desc>(__v3, __v5); __w4::__cas<_Desc>(__v2, __v4); __w4::__cas<_Desc>(__v4, __v5); __w4::__cas<_Desc>(__v2, __v3);
  __w4::__cas<_Desc>(__v6, __v7);
  __w4::__trn1(__v0, __v1); __w4::__trn1(__v2, __v3); __w4::__trn1(__v4, __v5);
  __w4::__cas<_Desc>(__v4, __v5); __w4::__cas<_Desc>(__v2, __v3);
  __w4::__trn2(__v6, __v7); __w4::__trn2(__v2, __v3); __w4::__cas<_Desc>(__v0, __v1);
  __w4::__trn2(__v4, __v5); __w4::__trn2(__v0, __v1);
  __w4::__cas<_Desc>(__v2, __v3); __w4::__cas<_Desc>(__v0, __v1);
  __w4::__trn1(__v2, __v3); __w4::__trn1(__v0, __v1);
  __w4::__cas<_Desc>(__v6, __v7); __w4::__cas<_Desc>(__v4, __v5);
  __w4::__trn1(__v4, __v5); __w4::__trn1(__v6, __v7);
  // clang-format on
}

// 64 elements in 16 x 4-lane vectors (135 vector CAS, 104 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void __sort64_regs(
    __simd_vector<_Tp, 4>& __v0,
    __simd_vector<_Tp, 4>& __v1,
    __simd_vector<_Tp, 4>& __v2,
    __simd_vector<_Tp, 4>& __v3,
    __simd_vector<_Tp, 4>& __v4,
    __simd_vector<_Tp, 4>& __v5,
    __simd_vector<_Tp, 4>& __v6,
    __simd_vector<_Tp, 4>& __v7,
    __simd_vector<_Tp, 4>& __v8,
    __simd_vector<_Tp, 4>& __v9,
    __simd_vector<_Tp, 4>& __va,
    __simd_vector<_Tp, 4>& __vb,
    __simd_vector<_Tp, 4>& __vc,
    __simd_vector<_Tp, 4>& __vd,
    __simd_vector<_Tp, 4>& __ve,
    __simd_vector<_Tp, 4>& __vf) noexcept {
  // clang-format off
  __w4::__cas<_Desc>(__v0, __v4); __w4::__cas<_Desc>(__v8, __vc); __w4::__cas<_Desc>(__v1, __v5); __w4::__cas<_Desc>(__v9, __vd);
  __w4::__cas<_Desc>(__v2, __v6); __w4::__cas<_Desc>(__va, __ve); __w4::__cas<_Desc>(__v3, __v7); __w4::__cas<_Desc>(__vb, __vf);
  __w4::__cas<_Desc>(__v0, __v8); __w4::__cas<_Desc>(__v4, __vc); __w4::__cas<_Desc>(__v1, __v9); __w4::__cas<_Desc>(__v5, __vd);
  __w4::__cas<_Desc>(__v2, __va); __w4::__cas<_Desc>(__v6, __ve); __w4::__cas<_Desc>(__v3, __vb); __w4::__cas<_Desc>(__v7, __vf);
  __w4::__cas<_Desc>(__v0, __v1); __w4::__cas<_Desc>(__v4, __v5); __w4::__cas<_Desc>(__v8, __v9); __w4::__cas<_Desc>(__vc, __vd);
  __w4::__cas<_Desc>(__v2, __v3); __w4::__cas<_Desc>(__v6, __v7); __w4::__cas<_Desc>(__va, __vb); __w4::__cas<_Desc>(__ve, __vf);
  __w4::__cas<_Desc>(__v0, __v2); __w4::__cas<_Desc>(__v4, __v6); __w4::__cas<_Desc>(__v8, __va); __w4::__cas<_Desc>(__vc, __ve);
  __w4::__cas<_Desc>(__v1, __v3); __w4::__cas<_Desc>(__v5, __v7); __w4::__cas<_Desc>(__v9, __vb); __w4::__cas<_Desc>(__vd, __vf);
  __w4::__cas<_Desc>(__vc, __v3); __w4::__cas<_Desc>(__ve, __v7); __w4::__cas<_Desc>(__v5, __va); __w4::__cas<_Desc>(__vd, __vb);
  __w4::__cas<_Desc>(__v8, __v1); __w4::__cas<_Desc>(__v9, __v6); __w4::__cas<_Desc>(__v4, __v2); __w4::__cas<_Desc>(__v4, __v8);
  __w4::__cas<_Desc>(__v1, __v2); __w4::__cas<_Desc>(__v7, __vb); __w4::__cas<_Desc>(__v5, __v6); __w4::__cas<_Desc>(__v9, __v3);
  __w4::__cas<_Desc>(__vc, __va); __w4::__cas<_Desc>(__vd, __ve); __w4::__cas<_Desc>(__vc, __v2); __w4::__cas<_Desc>(__vd, __v3);
  __w4::__cas<_Desc>(__v6, __va); __w4::__cas<_Desc>(__v5, __v9); __w4::__cas<_Desc>(__ve, __v7); __w4::__cas<_Desc>(__vd, __v6);
  __w4::__cas<_Desc>(__va, __v3); __w4::__cas<_Desc>(__vc, __v5); __w4::__cas<_Desc>(__v9, __v2); __w4::__cas<_Desc>(__v8, __v1);
  __w4::__cas<_Desc>(__v5, __v9); __w4::__cas<_Desc>(__ve, __v3); __w4::__cas<_Desc>(__v6, __va); __w4::__cas<_Desc>(__vd, __v2);
  __w4::__cas<_Desc>(__vc, __v1);

  __w4::__trn1(__v0, __v4); __w4::__trn1(__v8, __vc); __w4::__trn1(__v1, __v5); __w4::__trn1(__v9, __vd);
  __w4::__trn1(__v2, __v6); __w4::__trn1(__va, __ve); __w4::__trn1(__v3, __v7); __w4::__trn1(__vb, __vf);
  __w4::__rev2(__v4); __w4::__rev2(__vc); __w4::__rev2(__v5); __w4::__rev2(__vd); __w4::__rev2(__v6); __w4::__rev2(__ve); __w4::__rev2(__v7); __w4::__rev2(__vf);
  __w4::__cas<_Desc>(__v0, __v4); __w4::__cas<_Desc>(__v8, __vc); __w4::__cas<_Desc>(__v1, __v5); __w4::__cas<_Desc>(__v9, __vd);
  __w4::__cas<_Desc>(__v2, __v6); __w4::__cas<_Desc>(__va, __ve); __w4::__cas<_Desc>(__v3, __v7); __w4::__cas<_Desc>(__vb, __vf);
  __w4::__cas<_Desc>(__v2, __v4); __w4::__cas<_Desc>(__va, __vc); __w4::__cas<_Desc>(__v3, __v5); __w4::__cas<_Desc>(__vb, __vd);
  __w4::__cas<_Desc>(__v1, __v2); __w4::__cas<_Desc>(__v9, __va); __w4::__cas<_Desc>(__v3, __v4); __w4::__cas<_Desc>(__vb, __vc);
  __w4::__cas<_Desc>(__v5, __v6); __w4::__cas<_Desc>(__vd, __ve);
  __w4::__cas<_Desc>(__v8, __v1); __w4::__cas<_Desc>(__v9, __v2); __w4::__cas<_Desc>(__va, __v3); __w4::__cas<_Desc>(__vb, __v4);
  __w4::__cas<_Desc>(__vc, __v5); __w4::__cas<_Desc>(__vd, __v6); __w4::__cas<_Desc>(__ve, __v7);
  __w4::__trn1(__v0, __v8); __w4::__trn1(__v1, __v9); __w4::__trn1(__v2, __va); __w4::__trn1(__v3, __vb);
  __w4::__trn1(__v4, __vc); __w4::__trn1(__v5, __vd); __w4::__trn1(__v6, __ve); __w4::__trn1(__v7, __vf);
  __w4::__cas<_Desc>(__v0, __v8); __w4::__cas<_Desc>(__v1, __v9); __w4::__cas<_Desc>(__v2, __va); __w4::__cas<_Desc>(__v3, __vb);
  __w4::__cas<_Desc>(__v4, __vc); __w4::__cas<_Desc>(__v5, __vd); __w4::__cas<_Desc>(__v6, __ve); __w4::__cas<_Desc>(__v7, __vf);

  __w4::__rev2(__v0); __w4::__rev2(__v1); __w4::__rev2(__v2); __w4::__rev2(__v3); __w4::__rev2(__v4); __w4::__rev2(__v5); __w4::__rev2(__v6); __w4::__rev2(__v7);
  __w4::__ext<2>(__v8); __w4::__ext<2>(__v9); __w4::__ext<2>(__va); __w4::__ext<2>(__vb);
  __w4::__ext<2>(__vc); __w4::__ext<2>(__vd); __w4::__ext<2>(__ve); __w4::__ext<2>(__vf);
  __w4::__cas<_Desc>(__v0, __v8); __w4::__cas<_Desc>(__v1, __v9); __w4::__cas<_Desc>(__v2, __va); __w4::__cas<_Desc>(__v3, __vb);
  __w4::__cas<_Desc>(__v4, __vc); __w4::__cas<_Desc>(__v5, __vd); __w4::__cas<_Desc>(__v6, __ve); __w4::__cas<_Desc>(__v7, __vf);
  __w4::__cas<_Desc>(__v4, __v8); __w4::__cas<_Desc>(__v5, __v9); __w4::__cas<_Desc>(__v6, __va); __w4::__cas<_Desc>(__v7, __vb);
  __w4::__cas<_Desc>(__v2, __v4); __w4::__cas<_Desc>(__v3, __v5); __w4::__cas<_Desc>(__v6, __v8); __w4::__cas<_Desc>(__v7, __v9);
  __w4::__cas<_Desc>(__va, __vc); __w4::__cas<_Desc>(__vb, __vd);
  __w4::__cas<_Desc>(__v1, __v2); __w4::__cas<_Desc>(__v3, __v4); __w4::__cas<_Desc>(__v5, __v6); __w4::__cas<_Desc>(__v7, __v8);
  __w4::__cas<_Desc>(__v9, __va); __w4::__cas<_Desc>(__vb, __vc); __w4::__cas<_Desc>(__vd, __ve);

  __w4::__trn1(__v0, __v1); __w4::__trn1(__v2, __v3); __w4::__trn1(__v4, __v5); __w4::__trn1(__v6, __v7);
  __w4::__trn1(__v8, __v9); __w4::__trn1(__va, __vb); __w4::__trn1(__vc, __vd); __w4::__trn1(__ve, __vf);
  __w4::__cas<_Desc>(__v0, __v1); __w4::__cas<_Desc>(__v2, __v3); __w4::__cas<_Desc>(__v4, __v5); __w4::__cas<_Desc>(__v6, __v7);
  __w4::__cas<_Desc>(__v8, __v9); __w4::__cas<_Desc>(__va, __vb); __w4::__cas<_Desc>(__vc, __vd); __w4::__cas<_Desc>(__ve, __vf);
  __w4::__trn2(__v0, __v1); __w4::__trn2(__v2, __v3); __w4::__trn2(__v4, __v5); __w4::__trn2(__v6, __v7);
  __w4::__trn2(__v8, __v9); __w4::__trn2(__va, __vb); __w4::__trn2(__vc, __vd); __w4::__trn2(__ve, __vf);
  __w4::__cas<_Desc>(__v0, __v1); __w4::__cas<_Desc>(__v2, __v3); __w4::__cas<_Desc>(__v4, __v5); __w4::__cas<_Desc>(__v6, __v7);
  __w4::__cas<_Desc>(__v8, __v9); __w4::__cas<_Desc>(__va, __vb); __w4::__cas<_Desc>(__vc, __vd); __w4::__cas<_Desc>(__ve, __vf);
  __w4::__trn1(__v0, __v1); __w4::__trn1(__v2, __v3); __w4::__trn1(__v4, __v5); __w4::__trn1(__v6, __v7);
  __w4::__trn1(__v8, __v9); __w4::__trn1(__va, __vb); __w4::__trn1(__vc, __vd); __w4::__trn1(__ve, __vf);
  // clang-format on
}

template <size_t _KRows, bool _Desc, class _Tp>
_LIBCPP_NOINLINE inline void __sort_rows(void* __keys, size_t __len) noexcept {
  constexpr size_t __kL    = 4;
  constexpr size_t __khalf = _KRows / 2;
  const auto __kpad        = static_cast<__simd_vector<_Tp, __kL>>(__simd_sort_detail::__pad_value<_Desc, _Tp>());
  const size_t __full      = __len >> 2;
  const size_t __rem       = __len & 3;

  __simd_vector<_Tp, __kL> __v[_KRows];
  for (size_t __r = 0; __r < __khalf; ++__r)
    __v[__r] = __simd_sort_detail::__load_u<_Tp, __kL>(__keys, __r * __kL);
  const auto __vpart =
      __rem ? __w4::__shift_pad_in(__simd_sort_detail::__load_u<_Tp, __kL>(__keys, __len - __kL), __kpad, __rem)
            : __kpad;
  __v[__khalf] = (__khalf < __full) ? __simd_sort_detail::__load_u<_Tp, __kL>(__keys, __khalf * __kL) : __vpart;
  for (size_t __r = __khalf + 1; __r < _KRows; ++__r) {
    if (__r < __full)
      __v[__r] = __simd_sort_detail::__load_u<_Tp, __kL>(__keys, __r * __kL);
    else
      __v[__r] = (__r == __full) ? __vpart : __kpad;
  }

  if constexpr (_KRows == 2) {
    __w4::__sort8_regs<_Desc>(__v[0], __v[1]);
  } else if constexpr (_KRows == 4) {
    __w4::__sort16_regs<_Desc>(__v[0], __v[1], __v[2], __v[3]);
  } else if constexpr (_KRows == 8) {
    __w4::__sort32_regs<_Desc>(__v[0], __v[1], __v[2], __v[3], __v[4], __v[5], __v[6], __v[7]);
  } else {
    __w4::__sort64_regs<_Desc>(
        __v[0],
        __v[1],
        __v[2],
        __v[3],
        __v[4],
        __v[5],
        __v[6],
        __v[7],
        __v[8],
        __v[9],
        __v[10],
        __v[11],
        __v[12],
        __v[13],
        __v[14],
        __v[15]);
  }

  for (size_t __r = 0; __r < __khalf; ++__r)
    __simd_sort_detail::__store_u<_Tp, __kL>(__keys, __r * __kL, __v[__r]);
  for (size_t __r = __khalf; __r < _KRows; ++__r) {
    if (__r < __full)
      __simd_sort_detail::__store_u<_Tp, __kL>(__keys, __r * __kL, __v[__r]);
  }
  if (__rem) {
    auto __vp = __v[__khalf - 1];
    auto __vc = __v[__khalf];
    for (size_t __r = __khalf + 1; __r < _KRows; ++__r) {
      if (__r == __full) {
        __vp = __v[__r - 1];
        __vc = __v[__r];
      }
    }
    __simd_sort_detail::__store_u<_Tp, __kL>(__keys, __len - __kL, __w4::__shift_join_out(__vp, __vc, __rem));
  }
}

} // namespace __w4

// ============================================================================
// 8-lane vector sorting networks (N <= 16, 32, 64; N <= 8 delegates to __w4)
// ============================================================================
namespace __w8 {

using __simd_sort_detail::__cas;

template <class _Tp>
[[__nodiscard__]] _LIBCPP_ALWAYS_INLINE __simd_vector<_Tp, 8>
__shift_pad_in(__simd_vector<_Tp, 8> __v, __simd_vector<_Tp, 8> __pad, size_t __rem) noexcept {
  const size_t __s = 8 - __rem;
  if (__s & 4)
    __v = __builtin_shufflevector(__v, __pad, 4, 5, 6, 7, 8, 9, 10, 11);
  if (__s & 2)
    __v = __builtin_shufflevector(__v, __pad, 2, 3, 4, 5, 6, 7, 8, 9);
  if (__s & 1)
    __v = __builtin_shufflevector(__v, __pad, 1, 2, 3, 4, 5, 6, 7, 8);
  return __v;
}

template <class _Tp>
[[__nodiscard__]] _LIBCPP_ALWAYS_INLINE __simd_vector<_Tp, 8>
__shift_join_out(__simd_vector<_Tp, 8> __a, __simd_vector<_Tp, 8> __b, size_t __rem) noexcept {
  if (__rem & 4) {
    __a = __builtin_shufflevector(__a, __b, 4, 5, 6, 7, 8, 9, 10, 11);
    __b = __builtin_shufflevector(__b, __b, 4, 5, 6, 7, 4, 5, 6, 7);
  }
  if (__rem & 2) {
    __a = __builtin_shufflevector(__a, __b, 2, 3, 4, 5, 6, 7, 8, 9);
    __b = __builtin_shufflevector(__b, __b, 2, 3, 4, 5, 6, 7, 2, 3);
  }
  if (__rem & 1)
    __a = __builtin_shufflevector(__a, __b, 1, 2, 3, 4, 5, 6, 7, 8);
  return __a;
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __trn1(__simd_vector<_Tp, 8>& __a, __simd_vector<_Tp, 8>& __b) noexcept {
  auto __na = __builtin_shufflevector(__a, __b, 0, 8, 2, 10, 4, 12, 6, 14);
  auto __nb = __builtin_shufflevector(__a, __b, 1, 9, 3, 11, 5, 13, 7, 15);
  __a       = __na;
  __b       = __nb;
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __trn2(__simd_vector<_Tp, 8>& __a, __simd_vector<_Tp, 8>& __b) noexcept {
  auto __na = __builtin_shufflevector(__a, __b, 0, 1, 8, 9, 4, 5, 12, 13);
  auto __nb = __builtin_shufflevector(__a, __b, 2, 3, 10, 11, 6, 7, 14, 15);
  __a       = __na;
  __b       = __nb;
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __zip2(__simd_vector<_Tp, 8>& __a, __simd_vector<_Tp, 8>& __b) noexcept {
  auto __na = __builtin_shufflevector(__a, __b, 0, 1, 8, 9, 2, 3, 10, 11);
  auto __nb = __builtin_shufflevector(__a, __b, 4, 5, 12, 13, 6, 7, 14, 15);
  __a       = __na;
  __b       = __nb;
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __rev2(__simd_vector<_Tp, 8>& __a) noexcept {
  __a = __builtin_shufflevector(__a, __a, 1, 0, 3, 2, 5, 4, 7, 6);
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __rev4(__simd_vector<_Tp, 8>& __a) noexcept {
  __a = __builtin_shufflevector(__a, __a, 3, 2, 1, 0, 7, 6, 5, 4);
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __swap_pairs(__simd_vector<_Tp, 8>& __a) noexcept {
  __a = __builtin_shufflevector(__a, __a, 2, 3, 0, 1, 6, 7, 4, 5);
}

template <class _Tp>
_LIBCPP_ALWAYS_INLINE void __swap_halves(__simd_vector<_Tp, 8>& __a) noexcept {
  __a = __builtin_shufflevector(__a, __a, 4, 5, 6, 7, 0, 1, 2, 3);
}

// 16 elements in 2 x 8-lane vectors (10 vector CAS, 19 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void __sort16_regs(__simd_vector<_Tp, 8>& __v0, __simd_vector<_Tp, 8>& __v1) noexcept {
  // clang-format off
  __w8::__cas<_Desc>(__v0, __v1); __w8::__rev2(__v1); __w8::__cas<_Desc>(__v0, __v1); __w8::__trn1(__v0, __v1); __w8::__cas<_Desc>(__v0, __v1);
  __w8::__rev2(__v0); __w8::__swap_pairs(__v1); __w8::__cas<_Desc>(__v0, __v1); __w8::__trn1(__v0, __v1); __w8::__cas<_Desc>(__v0, __v1);
  __w8::__trn2(__v0, __v1); __w8::__cas<_Desc>(__v0, __v1); __w8::__rev4(__v0); __w8::__swap_halves(__v1); __w8::__cas<_Desc>(__v0, __v1);
  __w8::__trn1(__v0, __v1); __w8::__cas<_Desc>(__v0, __v1); __w8::__trn2(__v0, __v1); __w8::__cas<_Desc>(__v0, __v1);
  __w8::__zip2(__v0, __v1); __w8::__cas<_Desc>(__v0, __v1); __w8::__trn1(__v0, __v1);
  // clang-format on
}

// 32 elements in 4 x 8-lane vectors (26 vector CAS, 38 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void
__sort32_regs(__simd_vector<_Tp, 8>& __v0,
              __simd_vector<_Tp, 8>& __v1,
              __simd_vector<_Tp, 8>& __v2,
              __simd_vector<_Tp, 8>& __v3) noexcept {
  // clang-format off
  __w8::__cas<_Desc>(__v0, __v2); __w8::__cas<_Desc>(__v1, __v3); __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3);
  __w8::__cas<_Desc>(__v2, __v1);
  __w8::__rev2(__v2); __w8::__rev2(__v3);
  __w8::__cas<_Desc>(__v0, __v2); __w8::__cas<_Desc>(__v1, __v3); __w8::__cas<_Desc>(__v1, __v2);
  __w8::__trn1(__v0, __v1); __w8::__trn1(__v2, __v3);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3);
  __w8::__rev2(__v0); __w8::__rev2(__v2); __w8::__swap_pairs(__v1); __w8::__swap_pairs(__v3);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3); __w8::__cas<_Desc>(__v2, __v1);
  __w8::__trn1(__v0, __v2); __w8::__trn1(__v1, __v3);
  __w8::__cas<_Desc>(__v0, __v2); __w8::__cas<_Desc>(__v1, __v3);
  __w8::__trn2(__v0, __v2); __w8::__trn2(__v1, __v3);
  __w8::__cas<_Desc>(__v0, __v2); __w8::__cas<_Desc>(__v1, __v3);
  __w8::__rev4(__v0); __w8::__rev4(__v1); __w8::__swap_halves(__v2); __w8::__swap_halves(__v3);
  __w8::__cas<_Desc>(__v0, __v2); __w8::__cas<_Desc>(__v1, __v3); __w8::__cas<_Desc>(__v1, __v2);
  __w8::__trn1(__v0, __v1); __w8::__trn1(__v2, __v3);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3);
  __w8::__trn2(__v0, __v1); __w8::__trn2(__v2, __v3);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3);
  __w8::__zip2(__v0, __v1); __w8::__zip2(__v2, __v3);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3);
  __w8::__trn1(__v0, __v1); __w8::__trn1(__v2, __v3);
  // clang-format on
}

// 64 elements in 8 x 8-lane vectors (70 vector CAS, 76 shuffles, 0 constants).
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void __sort64_regs(
    __simd_vector<_Tp, 8>& __v0,
    __simd_vector<_Tp, 8>& __v1,
    __simd_vector<_Tp, 8>& __v2,
    __simd_vector<_Tp, 8>& __v3,
    __simd_vector<_Tp, 8>& __v4,
    __simd_vector<_Tp, 8>& __v5,
    __simd_vector<_Tp, 8>& __v6,
    __simd_vector<_Tp, 8>& __v7) noexcept {
  // clang-format off
  __w8::__cas<_Desc>(__v0, __v2); __w8::__cas<_Desc>(__v1, __v3); __w8::__cas<_Desc>(__v4, __v6); __w8::__cas<_Desc>(__v5, __v7);
  __w8::__cas<_Desc>(__v0, __v4); __w8::__cas<_Desc>(__v1, __v5); __w8::__cas<_Desc>(__v2, __v6); __w8::__cas<_Desc>(__v3, __v7);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3); __w8::__cas<_Desc>(__v4, __v5); __w8::__cas<_Desc>(__v6, __v7);
  __w8::__cas<_Desc>(__v2, __v4); __w8::__cas<_Desc>(__v3, __v5); __w8::__cas<_Desc>(__v1, __v4); __w8::__cas<_Desc>(__v3, __v6);
  __w8::__cas<_Desc>(__v1, __v2); __w8::__cas<_Desc>(__v3, __v4); __w8::__cas<_Desc>(__v5, __v6);
  __w8::__rev2(__v1); __w8::__rev2(__v3); __w8::__rev2(__v5); __w8::__rev2(__v7);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3); __w8::__cas<_Desc>(__v4, __v5); __w8::__cas<_Desc>(__v6, __v7);
  __w8::__cas<_Desc>(__v4, __v1); __w8::__cas<_Desc>(__v6, __v3); __w8::__cas<_Desc>(__v2, __v4); __w8::__cas<_Desc>(__v6, __v1);
  __w8::__cas<_Desc>(__v3, __v5);
  __w8::__trn1(__v0, __v2); __w8::__trn1(__v4, __v6); __w8::__trn1(__v1, __v3); __w8::__trn1(__v5, __v7);
  __w8::__cas<_Desc>(__v0, __v2); __w8::__cas<_Desc>(__v4, __v6); __w8::__cas<_Desc>(__v1, __v3); __w8::__cas<_Desc>(__v5, __v7);
  __w8::__rev2(__v0); __w8::__rev2(__v4); __w8::__rev2(__v1); __w8::__rev2(__v5);
  __w8::__swap_pairs(__v2); __w8::__swap_pairs(__v6); __w8::__swap_pairs(__v3); __w8::__swap_pairs(__v7);
  __w8::__cas<_Desc>(__v0, __v2); __w8::__cas<_Desc>(__v4, __v6); __w8::__cas<_Desc>(__v1, __v3); __w8::__cas<_Desc>(__v5, __v7);
  __w8::__cas<_Desc>(__v1, __v2); __w8::__cas<_Desc>(__v5, __v6); __w8::__cas<_Desc>(__v4, __v1); __w8::__cas<_Desc>(__v5, __v2);
  __w8::__cas<_Desc>(__v6, __v3);
  __w8::__trn1(__v0, __v4); __w8::__trn1(__v1, __v5); __w8::__trn1(__v2, __v6); __w8::__trn1(__v3, __v7);
  __w8::__cas<_Desc>(__v0, __v4); __w8::__cas<_Desc>(__v1, __v5); __w8::__cas<_Desc>(__v2, __v6); __w8::__cas<_Desc>(__v3, __v7);
  __w8::__trn2(__v0, __v4); __w8::__trn2(__v1, __v5); __w8::__trn2(__v2, __v6); __w8::__trn2(__v3, __v7);
  __w8::__cas<_Desc>(__v0, __v4); __w8::__cas<_Desc>(__v1, __v5); __w8::__cas<_Desc>(__v2, __v6); __w8::__cas<_Desc>(__v3, __v7);
  __w8::__rev4(__v0); __w8::__rev4(__v1); __w8::__rev4(__v2); __w8::__rev4(__v3);
  __w8::__swap_halves(__v4); __w8::__swap_halves(__v5); __w8::__swap_halves(__v6); __w8::__swap_halves(__v7);
  __w8::__cas<_Desc>(__v0, __v4); __w8::__cas<_Desc>(__v1, __v5); __w8::__cas<_Desc>(__v2, __v6); __w8::__cas<_Desc>(__v3, __v7);
  __w8::__cas<_Desc>(__v2, __v4); __w8::__cas<_Desc>(__v3, __v5); __w8::__cas<_Desc>(__v1, __v2); __w8::__cas<_Desc>(__v3, __v4);
  __w8::__cas<_Desc>(__v5, __v6);
  __w8::__trn1(__v0, __v1); __w8::__trn1(__v2, __v3); __w8::__trn1(__v4, __v5); __w8::__trn1(__v6, __v7);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3); __w8::__cas<_Desc>(__v4, __v5); __w8::__cas<_Desc>(__v6, __v7);
  __w8::__trn2(__v0, __v1); __w8::__trn2(__v2, __v3); __w8::__trn2(__v4, __v5); __w8::__trn2(__v6, __v7);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3); __w8::__cas<_Desc>(__v4, __v5); __w8::__cas<_Desc>(__v6, __v7);
  __w8::__zip2(__v0, __v1); __w8::__zip2(__v2, __v3); __w8::__zip2(__v4, __v5); __w8::__zip2(__v6, __v7);
  __w8::__cas<_Desc>(__v0, __v1); __w8::__cas<_Desc>(__v2, __v3); __w8::__cas<_Desc>(__v4, __v5); __w8::__cas<_Desc>(__v6, __v7);
  __w8::__trn1(__v0, __v1); __w8::__trn1(__v2, __v3); __w8::__trn1(__v4, __v5); __w8::__trn1(__v6, __v7);
  // clang-format on
}

template <size_t _KRows, bool _Desc, class _Tp>
_LIBCPP_NOINLINE inline void __sort_rows(void* __keys, size_t __len) noexcept {
  constexpr size_t __kL    = 8;
  constexpr size_t __khalf = _KRows / 2;
  const auto __kpad        = static_cast<__simd_vector<_Tp, __kL>>(__simd_sort_detail::__pad_value<_Desc, _Tp>());
  const size_t __full      = __len >> 3;
  const size_t __rem       = __len & 7;

  __simd_vector<_Tp, __kL> __v[_KRows];
  for (size_t __r = 0; __r < __khalf; ++__r)
    __v[__r] = __simd_sort_detail::__load_u<_Tp, __kL>(__keys, __r * __kL);
  const auto __vpart =
      __rem ? __w8::__shift_pad_in(__simd_sort_detail::__load_u<_Tp, __kL>(__keys, __len - __kL), __kpad, __rem)
            : __kpad;
  __v[__khalf] = (__khalf < __full) ? __simd_sort_detail::__load_u<_Tp, __kL>(__keys, __khalf * __kL) : __vpart;
  for (size_t __r = __khalf + 1; __r < _KRows; ++__r) {
    if (__r < __full)
      __v[__r] = __simd_sort_detail::__load_u<_Tp, __kL>(__keys, __r * __kL);
    else
      __v[__r] = (__r == __full) ? __vpart : __kpad;
  }

  if constexpr (_KRows == 2) {
    __w8::__sort16_regs<_Desc>(__v[0], __v[1]);
  } else if constexpr (_KRows == 4) {
    __w8::__sort32_regs<_Desc>(__v[0], __v[1], __v[2], __v[3]);
  } else {
    __w8::__sort64_regs<_Desc>(__v[0], __v[1], __v[2], __v[3], __v[4], __v[5], __v[6], __v[7]);
  }

  for (size_t __r = 0; __r < __khalf; ++__r)
    __simd_sort_detail::__store_u<_Tp, __kL>(__keys, __r * __kL, __v[__r]);
  for (size_t __r = __khalf; __r < _KRows; ++__r) {
    if (__r < __full)
      __simd_sort_detail::__store_u<_Tp, __kL>(__keys, __r * __kL, __v[__r]);
  }
  if (__rem) {
    auto __vp = __v[__khalf - 1];
    auto __vc = __v[__khalf];
    for (size_t __r = __khalf + 1; __r < _KRows; ++__r) {
      if (__r == __full) {
        __vp = __v[__r - 1];
        __vc = __v[__r];
      }
    }
    __simd_sort_detail::__store_u<_Tp, __kL>(__keys, __len - __kL, __w8::__shift_join_out(__vp, __vc, __rem));
  }
}

} // namespace __w8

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
      !is_const<_Tp>::value && !is_volatile<_Tp>::value && !is_same<_Canon, void>::value &&
      (__desugars_to_v<__less_tag, _Compare, _Tp, _Tp> || __desugars_to_v<__greater_tag, _Compare, _Tp, _Tp>);
  static constexpr size_t __value =
      __valid ? __simd_sort_detail::__config<_Canon>::__lanes * __simd_sort_detail::__config<_Canon>::__max_rows : 0;
};

template <class _Compare, class _Iter>
inline constexpr size_t __simd_sort_max_len = __simd_sort_max_len_impl<_Compare, _Iter>::__value;

// Precondition: 6 <= __len <= __simd_sort_max_len<_Compare, _Tp*>.
template <bool _Desc, class _Tp>
_LIBCPP_ALWAYS_INLINE void __simd_sort_small(_Tp* __keys, size_t __len) noexcept {
  using _Canon                = __simd_sort_detail::__canonical_t<_Tp>;
  constexpr size_t __kLanes   = __simd_sort_detail::__config<_Canon>::__lanes;
  constexpr size_t __kMaxRows = __simd_sort_detail::__config<_Canon>::__max_rows;

  if constexpr (__kLanes == 2) {
    if (__len <= 8)
      std::__simd_sort_detail::__w2::__sort_rows<4, _Desc, _Canon>(__keys, __len);
    else if (__len <= 16)
      std::__simd_sort_detail::__w2::__sort_rows<8, _Desc, _Canon>(__keys, __len);
    else if constexpr (__kMaxRows >= 16)
      std::__simd_sort_detail::__w2::__sort_rows<16, _Desc, _Canon>(__keys, __len);
  } else if constexpr (__kLanes == 4) {
    if (__len <= 8)
      std::__simd_sort_detail::__w4::__sort_rows<2, _Desc, _Canon>(__keys, __len);
    else if (__len <= 16)
      std::__simd_sort_detail::__w4::__sort_rows<4, _Desc, _Canon>(__keys, __len);
    else if (__len <= 32)
      std::__simd_sort_detail::__w4::__sort_rows<8, _Desc, _Canon>(__keys, __len);
    else if constexpr (__kMaxRows >= 16)
      std::__simd_sort_detail::__w4::__sort_rows<16, _Desc, _Canon>(__keys, __len);
  } else if constexpr (__kLanes == 8) {
    if (__len <= 8)
      std::__simd_sort_detail::__w4::__sort_rows<2, _Desc, _Canon>(__keys, __len);
    else if (__len <= 16)
      std::__simd_sort_detail::__w8::__sort_rows<2, _Desc, _Canon>(__keys, __len);
    else if (__len <= 32)
      std::__simd_sort_detail::__w8::__sort_rows<4, _Desc, _Canon>(__keys, __len);
    else if constexpr (__kMaxRows >= 8)
      std::__simd_sort_detail::__w8::__sort_rows<8, _Desc, _Canon>(__keys, __len);
  }
}

_LIBCPP_END_NAMESPACE_STD

#endif // _LIBCPP_VECTORIZE_ALGORITHMS

_LIBCPP_POP_MACROS

#endif // _LIBCPP___ALGORITHM_SIMD_SORT_H
