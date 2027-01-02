//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD log1p.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG1PF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG1PF_H

#include "src/__support/CPP/simd.h"

#if !defined(LIBC_MATH_HAS_NO_ERRNO) || !defined(LIBC_MATH_HAS_NO_EXCEPT) ||   \
    !defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)
#error "mathvec option macros must be defined on the command line"
#endif

#include "src/__support/math/log1pf.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

namespace log1pf_internal {

template <size_t N>
LIBC_INLINE cpp::simd<double, N> small(cpp::simd<double, N> x) {
  using D = cpp::simd<double, N>;
  const auto &c = math::double_eval::log1pf_internal::COEFFS;
  D x2 = x * x;
  D c0 = cpp::multiply_add(x, D(c[1]), D(c[0]));
  D c1 = cpp::multiply_add(x, D(c[3]), D(c[2]));
  D c2 = cpp::multiply_add(x, D(c[5]), D(c[4]));
  D d0 = cpp::multiply_add(x2, c1, c0);
  D d1 = cpp::multiply_add(x2, D(c[6]), c2);
  return cpp::multiply_add(x2, cpp::multiply_add(x2 * x2, d1, d0), x);
}

#if !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) ||                              \
    !defined(LIBC_MATH_HAS_SMALL_TABLES)
template <size_t N>
LIBC_INLINE cpp::simd<double, N> log_eval(cpp::simd<double, N> x) {
  using namespace acoshf_internal;
  using D = cpp::simd<double, N>;
  using U = cpp::simd<uint64_t, N>;
  U bits = cpp::bit_cast<U>(x);
  auto i = cpp::simd_cast<uint32_t>((bits >> 46) & 63ULL);
  auto e = cpp::simd_cast<int32_t>((bits + (1ULL << 46)) >> 52) - 1023;
  D hi = cpp::multiply_add(cpp::simd_cast<double>(e), D(0x1.62e42fefa39efp-1),
                           cpp::gather<D>(true, i, LOG_R));
  D r = cpp::gather<D>(true, i, R_LOG);
  U mant = (bits & 0x000f'ffff'ffff'ffffULL) | 0x3ff0'0000'0000'0000ULL;
  D m = cpp::bit_cast<D>(mant);
#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  D d = cpp::multiply_add(r, m, D(-1.0));
#else
  D c = cpp::bit_cast<D>(mant & 0x3fff'c000'0000'0000ULL);
  D d = cpp::multiply_add(r, m - c, cpp::gather<D>(true, i, C_LOG));
#endif
  D d2 = d * d;
  D c1 =
      cpp::multiply_add(d, D(0x1.55555555395f9p-2), D(-0x1.ffffffffffe03p-2));
  D c2 =
      cpp::multiply_add(d, D(0x1.9999c1bf8c3afp-3), D(-0x1.0000001be5329p-2));
  D c3 =
      cpp::multiply_add(d, D(0x1.1d94cd56b72d7p-3), D(-0x1.554f0ba9cee4bp-3));
  return cpp::multiply_add(d2 * d2, cpp::multiply_add(d2, c3, c2),
                           cpp::multiply_add(d2, c1, hi + d));
}
#endif

// Widen only as many lanes as fit in a native double vector.
template <bool IsSmall, size_t N>
LIBC_INLINE cpp::simd<float, N> evaluate(cpp::simd<float, N> x) {
  if constexpr (N > cpp::internal::native_vector_size<double>) {
    auto halves = cpp::split<N / 2, N - N / 2>(x);
    return cpp::concat(evaluate<IsSmall>(cpp::get<0>(halves)),
                       evaluate<IsSmall>(cpp::get<1>(halves)));
  } else {
    auto xd = cpp::simd_cast<double>(x);
    if constexpr (IsSmall)
      return cpp::simd_cast<float>(small(xd));
    else
      return cpp::simd_cast<float>(log_eval(xd + 1.0));
  }
}

} // namespace log1pf_internal

template <size_t N>
LIBC_INLINE cpp::simd<float, N> log1pf(cpp::simd<float, N> x) {
#if defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) &&                               \
    defined(LIBC_MATH_HAS_SMALL_TABLES)
  return cpp::map(x, [](float a) { return math::log1pf(a); });
#else
  using F = cpp::simd<float, N>;
  using U = cpp::simd<uint32_t, N>;
  U bits = cpp::bit_cast<U>(x);
  U abs = bits & 0x7fff'ffffU;
  // For |x| <= 2^-25 the correction cannot change rounding to nearest.
  // Selecting the original input also preserves negative zero.
  auto tiny = abs <= 0x3300'0000U;
  if (cpp::all_of(tiny))
    return x;

  // Classify by bits to preserve quiet NaN payloads and avoid a scalar call
  // for domain errors, poles, and signaling NaNs.
  auto passthrough = (bits == 0x7f80'0000U) | (abs >= 0x7fc0'0000U);
  auto special = (bits >= 0xbf80'0000U) | (abs >= 0x7f80'0000U);
  F result = x;
  if (LIBC_UNLIKELY(cpp::any_of(special))) {
    auto invalid = special & ~passthrough;
    F value = (bits == 0xbf80'0000U)
                  ? F(fputil::FPBits<float>::inf(Sign::NEG).get_val())
                  : F(fputil::FPBits<float>::quiet_nan().get_val());
    result = invalid ? value : x;
    if (cpp::all_of(tiny | special))
      return result;
  }

  auto small = abs <= 0x3c80'0000U;
  auto small_eval = small & ~tiny;
  auto log_eval = ~small & ~special;
  if (cpp::any_of(small_eval)) {
    result = small_eval
                 ? log1pf_internal::evaluate<true>(small_eval ? x : F(0.0f))
                 : result;
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
    result = (bits == 0x3540'0003U) ? F(0x1.7ffffep-21f) : result;
    result = (bits == 0x3710'001bU) ? F(0x1.1fffe6p-17f) : result;
    result = (bits == 0xb53f'fffdU) ? F(-0x1.800002p-21f) : result;
    result = (bits == 0xb70f'ffe5U) ? F(-0x1.20001ap-17f) : result;
    result = (bits == 0xbb0e'c8c4U) ? F(-0x1.1de14ap-9f) : result;
#endif
  }
  if (cpp::any_of(log_eval)) {
    result = log_eval ? log1pf_internal::evaluate<false>(log_eval ? x : F(0.0f))
                      : result;
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
    result = (bits == 0x3efd'81adU) ? F(0x1.9bddc2p-2f) : result;
    if (LIBC_UNLIKELY(cpp::any_of(log_eval & (bits >= 0x5518'5f82U) &
                                  (bits < 0x7f80'0000U)))) {
      result = (bits == 0x5518'5f82U) ? F(0x1.dfac9p+4f) : result;
      result = (bits == 0x5cd6'9e88U) ? F(0x1.45c146p+5f) : result;
      result = (bits == 0x5ee8'984eU) ? F(0x1.5c9442p+5f) : result;
      result = (bits == 0x65d8'90d3U) ? F(0x1.a9a3f2p+5f) : result;
      result = (bits == 0x6f31'a8ecU) ? F(0x1.08b512p+6f) : result;
      result = (bits == 0x7a17'f30aU) ? F(0x1.451436p+6f) : result;
#ifndef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
      result = (bits == 0x58f1'9e31U) ? F(0x1.1a576cp+5f) : result;
      result = (bits == 0x665e'7ca6U) ? F(0x1.af66cp+5f) : result;
      result = (bits == 0x79e7'ec37U) ? F(0x1.43ff6ep+6f) : result;
#endif
    }
#endif
  }
  return result;
#endif
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_LOG1PF_H
