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
#include "src/__support/FPUtil/sqrt.h"
#define LIBC_MATH_HAS_NO_ERRNO
#define LIBC_MATH_HAS_NO_EXCEPT
#define LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY
#include "src/__support/math/asinhf.h"

namespace LIBC_NAMESPACE_DECL {

#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX) &&  \
    !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS)

namespace asinhf_sse_prototype {

struct LogTable {
  using Pair = cpp::simd<double, 2>;
  Pair entries[1024]{};

  constexpr LogTable() {
    for (unsigned i = 0; i < 1024; ++i) {
      unsigned denominator = 2049 + 2 * i;
      double r =
          i ? ((33554432U + denominator / 2) / denominator) * 0x1p-14 : 1.0;
      double t = (1.0 - r) / (1.0 + r);
      double term = t;
      double sum = term;
      for (unsigned n = 3; n <= 47; n += 2) {
        term *= t * t;
        sum += term / n;
      }
      entries[i] = Pair{r, 2.0 * sum};
    }
  }
};

inline constexpr LogTable TABLE;

using D = cpp::simd<double, 2>;
using F = cpp::simd<float, 2>;

LIBC_ALWAYS_INLINE bool away_from_float_midpoint(D result) {
  using W = cpp::simd<uint32_t, 4>;
  constexpr uint32_t PERIOD = 1U << 29;
  constexpr uint32_t MIDPOINT = PERIOD / 2;
  // In [2^-4, 2^7), 2^-41 spans at most 2^15 binary64 steps.
  // Make the tested band twice as wide to cover both endpoints.
  constexpr uint32_t BAND = 1U << 16;
  constexpr uint32_t MASK = (PERIOD - 1) & ~(2 * BAND - 1);
  // Little-endian SSE2: only the low word of each binary64 lane matters.
  W bits = cpp::bit_cast<W>(result);
  return !cpp::any_of(((bits + BAND) & W{MASK, 0, MASK, 0}) == MIDPOINT);
}

// Inactive arguments are 1; active arguments are those from the asinhf log
// path, with approximate results in [2^-4, 2^7).
LIBC_ALWAYS_INLINE bool try_log(D x, D &result) {
  using U = cpp::simd<uint64_t, 2>;
  U bits = cpp::bit_cast<U>(x);
  auto index = cpp::simd_cast<uint32_t>((bits >> 42) & 1023ULL);
  D a = TABLE.entries[index[0]], b = TABLE.entries[index[1]];
  D r = __builtin_shufflevector(a, b, 0, 2);
  D log_r = __builtin_shufflevector(a, b, 1, 3);
  D e = cpp::simd_cast<double>(cpp::simd_cast<int32_t>(bits >> 52) - 1023);
  D m = cpp::bit_cast<D>((bits & 0x000f'ffff'ffff'ffffULL) |
                         0x3ff0'0000'0000'0000ULL);
  D d = m * r - 1.0;
  D d2 = d * d;
  D p = d + d2 * ((d * (1.0 / 3.0) - 0.5));
  result = (e * 0x1.62e42fefa39efp-1 + log_r) + p;

  // Round-to-nearest error budget for the fast result:
  // - Forming the ordinary argument changes its log by less than 2^-48:
  //   a*a is exact for binary32, and three rounded binary64 operations
  //   (add, sqrt, add) have relative error less than 4u, u = 2^-53.
  //   For a >= 2^24, the omitted asinh(a) - log(2a) is at most 1/(4a*a).
  // - With r rounded to a multiple of 2^-14 at each bin midpoint,
  //   |m*r - 1| <= 2^-10, including bin zero where r == 1. The cubic
  //   log1p remainder is at most 2^-42 / (1 - 2^-10).
  // - The table uses 2*atanh(t), 0 <= t <= 1/3. Its tail after degree
  //   47 is at most 2*t^49/(49*(1-t*t)); the positive terms accumulate
  //   fewer than 128 relative rounding factors, for total error < 2^-45.
  // - Rounding the residual and cubic, and reconstructing the result
  //   with |e| <= 128 and |result| < 128, contributes less than 2^-44.
  // Their sum is less than 2^-41. Reject results close enough to a
  // binary32 midpoint that this error could change the rounding.
  return away_from_float_midpoint(result);
}

} // namespace asinhf_sse_prototype
#endif

namespace mathvec {

namespace asinhf_internal {

template <size_t N>
LIBC_INLINE cpp::simd<double, N> sqrt(cpp::simd<double, N> x) {
#ifdef LIBC_TARGET_CPU_HAS_FPU_DOUBLE
  return __builtin_elementwise_sqrt(x);
#else
  // Avoid an external sqrt libcall on targets without binary64 hardware.
  return cpp::map(x, [](double lane) { return fputil::sqrt<double>(lane); });
#endif
}

#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX)
struct PairedLogTable {
  cpp::simd<double, 2> entries[64]{};
  constexpr PairedLogTable() {
    for (size_t i = 0; i < 64; ++i)
      entries[i] = {acoshf_internal::R_LOG[i], acoshf_internal::LOG_R[i]};
  }
};
inline constexpr PairedLogTable PAIRED_LOG;
#endif

template <bool ExactProduct = false, size_t N>
LIBC_INLINE cpp::simd<double, N> log_eval(cpp::simd<double, N> x) {
#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX) &&  \
    !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS)
  if constexpr (N == 2 && !ExactProduct) {
    cpp::simd<double, 2> approx;
    if (asinhf_sse_prototype::try_log(x, approx))
      return approx;
  }
#endif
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
  D r, log_r;
#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX)
  if constexpr (N == 2 && !ExactProduct) {
    D a = PAIRED_LOG.entries[index[0]], b = PAIRED_LOG.entries[index[1]];
    r = __builtin_shufflevector(a, b, 0, 2);
    log_r = __builtin_shufflevector(a, b, 1, 3);
  } else
#endif
  {
    r = cpp::gather<D>(true, index, R_LOG);
    log_r = cpp::gather<D>(true, index, LOG_R);
  }
  D hi = cpp::multiply_add(exponent, D(0x1.62e42fefa39efp-1), log_r);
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
#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX)
    // c and r have short significands, so c*r - 1 reconstructs C_LOG exactly.
    d = cpp::multiply_add(r, m - c, r * c - 1.0);
#else
    d = cpp::multiply_add(r, m - c, cpp::gather<D>(true, index, C_LOG));
#endif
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

#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
// The scalar corrections leave these magnitudes unchanged in RN.
inline constexpr uint32_t KEYS[] = {
    0x4bdd65a5, 0x4c803f2c, 0x4f8ffb03, 0x5c569e88, 0x5e68984e,
    0x62f7a05a, 0x655890d3, 0x65de7ca6, 0x6eb1a8ec, 0x76be09de,
    0x7997f30a, 0x45abaf26, 0x49d29048,
#ifndef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
    0x7967ec37, 0x58719e31, 0x71699003, 0x45e19b90,
#endif
};
inline constexpr float VALUES[] = {
    0x1.1e0696p4f, 0x1.2b786cp4f, 0x1.6fdd34p4f, 0x1.45c146p5f, 0x1.5c9442p5f,
    0x1.8efc9ap5f, 0x1.a9a3f2p5f, 0x1.af66cp5f,  0x1.08b512p6f, 0x1.35569p6f,
    0x1.451436p6f, 0x1.29becap3f, 0x1.e1b92p3f,
#ifndef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
    0x1.43ff6ep6f, 0x1.1a576cp5f, 0x1.17aa2p6f,  0x1.327c5cp3f,
#endif
};
#endif

#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX) &&  \
    !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS)
constexpr uint32_t correction_slot(uint32_t key) {
  return ((key >> 2) ^ (key >> 8)) & 31U;
}

template <bool LargeOnly> struct Corrections {
  uint64_t entries[32]{};
  bool unique = true;

  constexpr Corrections() {
    for (size_t i = 0; i < sizeof(KEYS) / sizeof(KEYS[0]); ++i) {
      uint32_t key = KEYS[i];
      if (LargeOnly && key < 0x4b80'0000U)
        continue;
      auto &entry = entries[correction_slot(key)];
      unique &= entry == 0;
      entry = (uint64_t(key) << 32) | cpp::bit_cast<uint32_t>(VALUES[i]);
    }
  }
};
inline constexpr Corrections<true> LARGE_CORRECTIONS;
inline constexpr Corrections<false> ALL_CORRECTIONS;
static_assert(ALL_CORRECTIONS.unique,
              "asinhf correction keys must not collide");
static_assert(LARGE_CORRECTIONS.unique,
              "large asinhf correction keys must not collide");

LIBC_ALWAYS_INLINE uint32_t correct_large_lane(uint32_t key, uint32_t mag) {
  uint64_t entry = LARGE_CORRECTIONS.entries[correction_slot(key)];
  return (entry >> 32) == key ? uint32_t(entry) : mag;
}

LIBC_ALWAYS_INLINE cpp::simd<float, 2> large_log_pair(cpp::simd<float, 2> x) {
  return cpp::simd_cast<float>(log_eval<true>(cpp::simd_cast<double>(x) * 2.0));
}

LIBC_ALWAYS_INLINE cpp::simd<float, 4>
large_finite(cpp::simd<uint32_t, 4> bits, cpp::simd<uint32_t, 4> abs) {
  using F = cpp::simd<float, 4>;
  using U = cpp::simd<uint32_t, 4>;
  auto halves = cpp::split<2, 2>(cpp::bit_cast<F>(abs));
  U mag = cpp::bit_cast<U>(cpp::concat(large_log_pair(cpp::get<0>(halves)),
                                       large_log_pair(cpp::get<1>(halves))));
  U corrected{
      correct_large_lane(abs[0], mag[0]), correct_large_lane(abs[1], mag[1]),
      correct_large_lane(abs[2], mag[2]), correct_large_lane(abs[3], mag[3])};
  return cpp::bit_cast<F>(corrected | (bits & 0x8000'0000U));
}
#endif

} // namespace asinhf_internal

template <size_t N>
#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX) &&  \
    !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS)
LIBC_ALWAYS_INLINE
#else
LIBC_INLINE
#endif
    cpp::simd<float, N> asinhf(cpp::simd<float, N> x) {
  using F = cpp::simd<float, N>;
  using U = cpp::simd<uint32_t, N>;
  U bits = cpp::bit_cast<U>(x);
  U abs = bits & 0x7fff'ffffU;
#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX) &&  \
    !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS)
  if constexpr (N == 4) {
    if (cpp::all_of((abs >= 0x4b80'0000U) & (abs < 0x7f80'0000U)))
      return asinhf_internal::large_finite(bits, abs);
    auto halves = cpp::split<2, 2>(x);
    return cpp::concat(asinhf(cpp::get<0>(halves)),
                       asinhf(cpp::get<1>(halves)));
  }
#endif
#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX) &&  \
    !defined(LIBC_MATH_HAS_SKIP_ACCURATE_PASS)
  if constexpr (N == 2) {
    // Below the first correction key, an all-ordinary pair needs no masks.
    if (cpp::all_of((abs > 0x3e00'0000U) & (abs < 0x45ab'af26U))) {
      using D = cpp::simd<double, 2>;
      D a = cpp::simd_cast<double>(cpp::bit_cast<F>(abs));
      D arg = a + asinhf_internal::sqrt(cpp::multiply_add(a, a, D(1.0)));
      F mag = cpp::simd_cast<float>(asinhf_internal::log_eval(arg));
      return cpp::bit_cast<F>(cpp::bit_cast<U>(mag) | (bits & 0x8000'0000U));
    }
  }
#endif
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
      F mag;
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
      auto large = abs >= 0x4b80'0000U;
#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX)
      D a = cpp::simd_cast<double>(regular ? cpp::bit_cast<F>(abs) : F(0.5f));
      D doubled = a * 2.0;
      D arg = doubled;
      auto needs_sqrt = regular & ~large;
      if (cpp::any_of(needs_sqrt)) {
        D ordinary = a + asinhf_internal::sqrt(cpp::multiply_add(a, a, D(1.0)));
        arg = cpp::simd_cast<bool>(needs_sqrt) ? ordinary : doubled;
      }
      // Use the same reduction for both cases. For doubled binary32
      // arguments, its split residual reconstructs the exact product.
      mag = cpp::simd_cast<float>(asinhf_internal::log_eval(arg));
#else
      D a = cpp::simd_cast<double>(regular ? cpp::bit_cast<F>(abs) : F(0.0f));
      if (cpp::all_of(~regular | large)) {
        D arg = cpp::simd_cast<bool>(regular) ? a * 2.0 : D(1.0);
        mag = cpp::simd_cast<float>(asinhf_internal::log_eval<true>(arg));
      } else {
        D arg = a + asinhf_internal::sqrt(cpp::multiply_add(a, a, D(1.0)));
        arg = cpp::simd_cast<bool>(regular & large) ? a * 2.0 : arg;
        mag = cpp::simd_cast<float>(asinhf_internal::log_eval(arg));
      }
#endif
#else
      D a = cpp::simd_cast<double>(regular ? cpp::bit_cast<F>(abs) : F(0.0f));
      D arg = a + asinhf_internal::sqrt(cpp::multiply_add(a, a, D(1.0)));
      mag = cpp::simd_cast<float>(asinhf_internal::log_eval(arg));
#endif
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
      using asinhf_internal::KEYS;
      using asinhf_internal::VALUES;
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
#if defined(LIBC_TARGET_CPU_HAS_SSE2) && !defined(LIBC_TARGET_CPU_HAS_AVX)
      if (LIBC_UNLIKELY(cpp::any_of(possible))) {
        U mag_bits = cpp::bit_cast<U>(mag);
        for (size_t lane = 0; lane < N; ++lane) {
          uint32_t key = abs[lane];
          uint64_t entry = asinhf_internal::ALL_CORRECTIONS
                               .entries[asinhf_internal::correction_slot(key)];
          if ((entry >> 32) == key)
            mag_bits[lane] = uint32_t(entry);
        }
        mag = cpp::bit_cast<F>(mag_bits);
      }
#else
      if (LIBC_UNLIKELY(cpp::any_of(possible)))
        for (size_t i = 0; i < sizeof(KEYS) / sizeof(KEYS[0]); ++i)
          mag = (abs == KEYS[i]) ? VALUES[i] : mag;
#endif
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
