//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation for single-precision SIMD asinh.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_ASINHF_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_ASINHF_H

#include "src/__support/CPP/simd.h"
#define LIBC_MATH_HAS_NO_ERRNO
#define LIBC_MATH_HAS_NO_EXCEPT
#define LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#include "src/__support/math/asinhf.h"

namespace LIBC_NAMESPACE_DECL {

namespace mathvec {

namespace asinhf_internal {

template <bool ExactProduct = false, size_t N>
LIBC_INLINE cpp::simd<double, N> log_eval(cpp::simd<double, N> x) {
  using D = cpp::simd<double, N>;
  using U = cpp::simd<uint64_t, N>;
  U bits = cpp::bit_cast<U>(x);
  U mantissa = (bits & 0x000f'ffff'ffff'ffffULL) | 0x3ff0'0000'0000'0000ULL;
  D m = cpp::bit_cast<D>(mantissa);
#if defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS) &&                               \
    defined(LIBC_MATH_HAS_SMALL_TABLES)
  auto e = cpp::simd_cast<double>(cpp::simd_cast<int32_t>(bits >> 52) - 1023);
  D d = m - 1.0;
  constexpr double C[] = {-0x1.ffff09a15a555p-2, 0x1.55350257eb492p-2,
                          -0x1.fd0649c8116b3p-3, 0x1.8814186a6a587p-3,
                          -0x1.194a9c269ae3p-3,  0x1.4389c5fa07e93p-4,
                          -0x1.ea7bb4f18dbccp-6, 0x1.5d864e41667eep-8};
  D d2 = d * d;
  D c0 = cpp::multiply_add(d, D(C[1]), D(C[0]));
  D c1 = cpp::multiply_add(d, D(C[3]), D(C[2]));
  D c2 = cpp::multiply_add(d, D(C[5]), D(C[4]));
  D c3 = cpp::multiply_add(d, D(C[7]), D(C[6]));
  D p = cpp::multiply_add(d2 * d2, cpp::multiply_add(d2, c3, c2),
                          cpp::multiply_add(d2, c1, c0));
  return cpp::multiply_add(d2, p,
                           cpp::multiply_add(e, D(0x1.62e42fefa39efp-1), d));
#else
  using namespace acoshf_internal;
  D exponent = cpp::simd_cast<double>(
      cpp::simd_cast<int32_t>((bits + (1ULL << 46)) >> 52) - 1023);
  auto index = cpp::simd_cast<uint32_t>((bits >> 46) & 63ULL);
  D hi = cpp::multiply_add(exponent, D(0x1.62e42fefa39efp-1),
                           cpp::gather<D>(true, index, LOG_R));
  D r = cpp::gather<D>(true, index, R_LOG);
#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
  D d = cpp::multiply_add(r, m, D(-1.0));
#else
  D d;
  if constexpr (ExactProduct) {
    // The argument is twice a binary32 value. Its significand and the
    // table reciprocal multiply exactly in binary64.
    d = r * m - 1.0;
  } else {
    D c = cpp::bit_cast<D>(mantissa & 0x3fff'c000'0000'0000ULL);
    d = cpp::multiply_add(r, m - c, cpp::gather<D>(true, index, C_LOG));
  }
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
#endif
}

} // namespace asinhf_internal

template <size_t N>
LIBC_INLINE cpp::simd<float, N> asinhf(cpp::simd<float, N> x) {
  using F = cpp::simd<float, N>;
  using U = cpp::simd<uint32_t, N>;
  U bits = cpp::bit_cast<U>(x);
  U abs = bits & 0x7fff'ffffU;
  auto tiny = abs <= 0x3280'0000U;
  if (cpp::all_of(tiny))
    return x;
  auto special = abs >= 0x7f80'0000U;
  auto signaling = special & (abs > 0x7f80'0000U) & (abs < 0x7fc0'0000U);
  F result = signaling ? F(fputil::FPBits<float>::quiet_nan().get_val()) : x;
  if (cpp::all_of(tiny | special))
    return result;

  if constexpr (N > cpp::internal::native_vector_size<double>) {
    auto halves = cpp::split<N / 2, N - N / 2>(x);
    return cpp::concat(asinhf(cpp::get<0>(halves)),
                       asinhf(cpp::get<1>(halves)));
  } else {
    using D = cpp::simd<double, N>;
    auto small = ~tiny & (abs <= 0x3e00'0000U);
    if (cpp::any_of(small)) {
      D xd = cpp::simd_cast<double>(small ? x : F(0.0f));
      D x2 = xd * xd, x4 = x2 * x2;
      D c0 = cpp::multiply_add(x2, D(0x1.333333330f782p-4),
                               D(-0x1.555555555551ap-3));
      D c1 = cpp::multiply_add(x2, D(0x1.f1c67120a7cf1p-6),
                               D(-0x1.6db6dafa7f405p-5));
      D c2 = cpp::multiply_add(x2, D(0x1.10450cf441118p-6),
                               D(-0x1.6e4b0e52674d3p-6));
      D p = cpp::multiply_add(x4, cpp::multiply_add(x4, c2, c1), c0);
      result = small ? cpp::simd_cast<float>(cpp::multiply_add(xd * x2, p, xd))
                     : result;
    }
    auto regular = (abs > 0x3e00'0000U) & ~special;
    if (cpp::any_of(regular)) {
      D a = cpp::simd_cast<double>(regular ? cpp::bit_cast<F>(abs) : F(0.0f));
      F mag;
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
      auto large = abs >= 0x4b80'0000U;
      if (cpp::all_of(~regular | large)) {
        D arg = cpp::simd_cast<bool>(regular) ? a * 2.0 : D(1.0);
        mag = cpp::simd_cast<float>(asinhf_internal::log_eval<true>(arg));
      } else {
        D arg = a + __builtin_elementwise_sqrt(cpp::multiply_add(a, a, D(1.0)));
        arg = cpp::simd_cast<bool>(regular & large) ? a * 2.0 : arg;
        mag = cpp::simd_cast<float>(asinhf_internal::log_eval(arg));
      }
#else
      D arg = a + __builtin_elementwise_sqrt(cpp::multiply_add(a, a, D(1.0)));
      mag = cpp::simd_cast<float>(asinhf_internal::log_eval(arg));
#endif
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
      // The scalar corrections leave these magnitudes unchanged in RN.
      constexpr uint32_t KEYS[] = {
          0x4bdd65a5, 0x4c803f2c, 0x4f8ffb03, 0x5c569e88, 0x5e68984e,
          0x62f7a05a, 0x655890d3, 0x65de7ca6, 0x6eb1a8ec, 0x76be09de,
          0x7997f30a, 0x45abaf26, 0x49d29048,
#ifndef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
          0x7967ec37, 0x58719e31, 0x71699003, 0x45e19b90,
#endif
      };
      constexpr float VALUES[] = {
          0x1.1e0696p4f, 0x1.2b786cp4f, 0x1.6fdd34p4f, 0x1.45c146p5f,
          0x1.5c9442p5f, 0x1.8efc9ap5f, 0x1.a9a3f2p5f, 0x1.af66cp5f,
          0x1.08b512p6f, 0x1.35569p6f,  0x1.451436p6f, 0x1.29becap3f,
          0x1.e1b92p3f,
#ifndef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
          0x1.43ff6ep6f, 0x1.1a576cp5f, 0x1.17aa2p6f,  0x1.327c5cp3f,
#endif
      };
      auto possible = regular & (abs >= 0x45abaf26U);
#ifdef LIBC_TARGET_CPU_HAS_AVX2
      // Reject most lanes with two cheap bitset probes before the exact scan.
      constexpr auto FILTERS = [](const auto &keys) {
        struct Filters {
          uint32_t low, high;
        } filters{};
        for (uint32_t key : keys) {
          filters.low |= 1U << (key & 31U);
          filters.high |= 1U << ((key >> 5) & 31U);
        }
        return filters;
      }(KEYS);
      U low = U(FILTERS.low) >> (abs & 31U);
      U high = U(FILTERS.high) >> ((abs >> 5) & 31U);
      possible &= ((low & high) & 1U) != 0U;
#endif
      if (LIBC_UNLIKELY(cpp::any_of(possible)))
        for (size_t i = 0; i < sizeof(KEYS) / sizeof(KEYS[0]); ++i)
          mag = (abs == KEYS[i]) ? VALUES[i] : mag;
#endif
      F signed_result =
          cpp::bit_cast<F>(cpp::bit_cast<U>(mag) | (bits & 0x8000'0000U));
      result = regular ? signed_result : result;
    }
    return result;
  }
}

} // namespace mathvec

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_ASINHF_H
