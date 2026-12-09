//===-- SIMD helpers for single-precision sinh and cosh ----------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHFCOSHF_UTILS_H
#define LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHFCOSHF_UTILS_H

#include "src/__support/CPP/simd.h"
#include "src/__support/math/exp10f_utils.h"

namespace LIBC_NAMESPACE_DECL {
namespace mathvec {
namespace sinhfcoshf_internal {

template <size_t N>
LIBC_INLINE cpp::simd<double, N> scale(cpp::simd<int32_t, N> k) {
  using I = cpp::simd<int64_t, N>;
  using U = cpp::simd<uint64_t, N>;
  auto mid = cpp::gather<I>(true, k & ExpBase::MID_MASK, ExpBase::EXP_2_MID);
  U high = cpp::simd_cast<uint64_t>(k >> ExpBase::MID_BITS) << 52;
  return cpp::bit_cast<cpp::simd<double, N>>(cpp::bit_cast<U>(mid) + high);
}

struct NegativeScale {
  uint64_t bits[1 << ExpBase::MID_BITS]{};
  constexpr NegativeScale() {
    bits[0] = static_cast<uint64_t>(ExpBase::EXP_2_MID[0]);
    for (int i = 1; i <= ExpBase::MID_MASK; ++i)
      bits[i] = static_cast<uint64_t>(
                    ExpBase::EXP_2_MID[(1 << ExpBase::MID_BITS) - i]) -
                (uint64_t(1) << 52);
  }
};

LIBC_INLINE_VAR constexpr NegativeScale NEGATIVE_SCALE;

template <size_t N>
LIBC_INLINE void paired_scales(cpp::simd<int32_t, N> k, cpp::simd<double, N> &p,
                               cpp::simd<double, N> &m) {
  using D = cpp::simd<double, N>;
  using I = cpp::simd<int64_t, N>;
  using U = cpp::simd<uint64_t, N>;
  auto index = k & ExpBase::MID_MASK;
  U high = cpp::simd_cast<uint64_t>(k >> ExpBase::MID_BITS) << 52;
  auto pos = cpp::gather<I>(true, index, ExpBase::EXP_2_MID);
  auto neg = cpp::gather<U>(true, index, NEGATIVE_SCALE.bits);
  // Negating k negates its high part and borrows one when the index is nonzero.
  // The negative table includes that borrow.
  p = cpp::bit_cast<D>(cpp::bit_cast<U>(pos) + high);
  m = cpp::bit_cast<D>(neg - high);
}

template <bool IsSinh, size_t N>
LIBC_INLINE cpp::simd<double, N> exp_pm_eval(cpp::simd<double, N> x) {
  using D = cpp::simd<double, N>;
  cpp::simd<int32_t, N> k;
#ifdef LIBC_TARGET_CPU_HAS_NEAREST_INT
  k = cpp::simd_cast<int32_t>(cpp::roundeven(x * ExpBase::LOG2_B));
#else
  D half = (x < 0.0) ? D(-0.5) : D(0.5);
  k = cpp::simd_cast<int32_t>(cpp::multiply_add(x, D(ExpBase::LOG2_B), half));
#endif
  D kd = cpp::simd_cast<double>(k);
  D p, m;
#if defined(LIBC_TARGET_CPU_HAS_AVX2) && defined(LIBC_TARGET_CPU_HAS_FMA_DOUBLE)
  if constexpr (!IsSinh)
    paired_scales<N>(k, p, m);
  else
#elif defined(LIBC_TARGET_CPU_HAS_AVX2)
  if constexpr (IsSinh)
    paired_scales<N>(k, p, m);
  else
#endif
  {
    p = scale(k);
    m = scale(-k);
  }
  D sum = p + m, diff = p - m;
  D dx = cpp::multiply_add(kd, D(ExpBase::M_LOGB_2_LO),
                           cpp::multiply_add(kd, D(ExpBase::M_LOGB_2_HI), x));
  D dx2 = dx * dx;
  const auto &c = ExpBase::COEFFS;
  D even = cpp::multiply_add(
      dx2, cpp::multiply_add(dx2, D(c[2] * 0.5), D(c[0] * 0.5)), D(0.5));
  D odd = cpp::multiply_add(
      dx2, cpp::multiply_add(dx2, D(c[3] * 0.5), D(c[1] * 0.5)), D(0.5));
  if constexpr (IsSinh)
    return cpp::multiply_add(dx * sum, odd, even * diff);
  else
    return cpp::multiply_add(dx * diff, odd, even * sum);
}

template <bool IsSinh, size_t N>
LIBC_INLINE cpp::simd<float, N> overflow_or_nan(cpp::simd<uint32_t, N> bits,
                                                cpp::simd<uint32_t, N> abs) {
  using F = cpp::simd<float, N>;
  using U = cpp::simd<uint32_t, N>;
  U inf(0x7f80'0000U);
  if constexpr (IsSinh)
    inf |= bits & 0x8000'0000U;
  auto nan = abs > 0x7f80'0000U;
  F value = cpp::bit_cast<F>(IsSinh ? bits : abs);
  F nan_value = (nan ? value : F(0.0f)) + F(1.0f);
  return nan ? nan_value : cpp::bit_cast<F>(inf);
}

template <size_t N>
LIBC_INLINE cpp::simd<float, N> sinh_small(cpp::simd<float, N> x) {
  using D = cpp::simd<double, N>;
  D xd = cpp::simd_cast<double>(x);
  D x2 = xd * xd;
  D p =
      cpp::multiply_add(x2, D(0x1.a02b5a284013cp-13), D(0x1.111110d239f1fp-7));
  p = cpp::multiply_add(x2, p, D(0x1.5555555556583p-3)) * x2;
  return cpp::simd_cast<float>(cpp::multiply_add(xd, p, xd));
}

#if defined(LIBC_TARGET_CPU_HAS_AVX2) &&                                       \
    !defined(LIBC_TARGET_CPU_HAS_FMA_DOUBLE)
template <bool Small, size_t N>
LIBC_INLINE cpp::simd<float, N> sinh_masked(cpp::simd<float, N> x) {
  using F = cpp::simd<float, N>;
  if constexpr (N > cpp::internal::native_vector_size<double>) {
    auto halves = cpp::split<N / 2, N - N / 2>(x);
    return cpp::concat(sinh_masked<Small>(cpp::get<0>(halves)),
                       sinh_masked<Small>(cpp::get<1>(halves)));
  } else {
    if (cpp::all_of(x == 0.0f))
      return F(0.0f);
    if constexpr (Small)
      return sinh_small(x);
    else
      return cpp::simd_cast<float>(
          exp_pm_eval<true>(cpp::simd_cast<double>(x)));
  }
}
#endif

template <size_t N>
LIBC_INLINE cpp::simd<float, N> cosh_regular_or_one(cpp::simd<float, N> x) {
  if constexpr (N > cpp::internal::native_vector_size<double>) {
    auto halves = cpp::split<N / 2, N - N / 2>(x);
    return cpp::concat(cosh_regular_or_one(cpp::get<0>(halves)),
                       cosh_regular_or_one(cpp::get<1>(halves)));
  } else {
#if !defined(LIBC_TARGET_CPU_HAS_AVX2) ||                                      \
    !defined(LIBC_TARGET_CPU_HAS_FMA_DOUBLE)
    if (cpp::all_of(x == 0.0f))
      return cpp::simd<float, N>(1.0f);
#endif
    // The exponential kernel returns exactly 1 for zero-filled lanes.
    return cpp::simd_cast<float>(exp_pm_eval<false>(cpp::simd_cast<double>(x)));
  }
}

template <size_t N>
LIBC_INLINE cpp::simd<float, N> evaluate_cosh(cpp::simd<float, N> x) {
  using F = cpp::simd<float, N>;
  using U = cpp::simd<uint32_t, N>;
  U abs = cpp::bit_cast<U>(x) & 0x7fff'ffffU;
  // Largest binary32 |x| with cosh(x) <= 1 + 2^-24.
  auto tiny = abs <= 0x39b5'04f3U;
  if (cpp::all_of(tiny))
    return F(1.0f);
  auto large = abs >= 0x42b4'0000U;
  auto regular = ~(tiny | large);
  // Inactive lanes use +0; the regular kernel already returns 1 for them.
  F result = cpp::any_of(regular)
                 ? cosh_regular_or_one(cpp::bit_cast<F>(regular ? abs : U(0)))
                 : F(1.0f);
  if (LIBC_UNLIKELY(cpp::any_of(large)))
    result = large ? overflow_or_nan<false, N>(abs, abs) : result;
  return result;
}

template <bool IsSinh, size_t N>
LIBC_INLINE cpp::simd<float, N> evaluate(cpp::simd<float, N> x) {
  if constexpr (!IsSinh)
    return evaluate_cosh(x);
  using F = cpp::simd<float, N>;
  using U = cpp::simd<uint32_t, N>;
  U bits = cpp::bit_cast<U>(x);
  U abs = bits & 0x7fff'ffffU;
  constexpr uint32_t TINY = 0x3280'0000U;
  auto direct = abs <= TINY;
  if constexpr (IsSinh) {
#ifndef LIBC_MATH_HAS_SKIP_ACCURATE_PASS
    direct |= abs == 0x3a12'85ffU;
#endif
  }
  F result = IsSinh ? x : F(1.0f);
  if (cpp::all_of(direct))
    return result;

  auto large = abs >= 0x42b4'0000U;
  if constexpr (N > cpp::internal::native_vector_size<double>) {
    // No widening or split is needed if every lane overflows or is nonfinite.
    if (cpp::all_of(direct | large))
      return large ? overflow_or_nan<IsSinh, N>(bits, abs) : result;
#if defined(LIBC_TARGET_CPU_HAS_AVX2) &&                                       \
    !defined(LIBC_TARGET_CPU_HAS_FMA_DOUBLE)
    constexpr uint32_t LIMIT = 0x3da0'0000U;
    auto regular = (abs > LIMIT) & ~large;
    auto small = ~direct & (abs <= LIMIT);
    // Zero is neutral for both kernels. Keep the original direct lanes,
    // including negative zero, when merging the results.
    result = regular ? sinh_masked<false>(regular ? x : F(0.0f)) : x;
    if (cpp::any_of(small))
      result = small ? sinh_masked<true>(small ? x : F(0.0f)) : result;
    if (LIBC_UNLIKELY(cpp::any_of(large)))
      result = large ? overflow_or_nan<true, N>(bits, abs) : result;
    return result;
#else
    auto halves = cpp::split<N / 2, N - N / 2>(x);
    return cpp::concat(evaluate<IsSinh>(cpp::get<0>(halves)),
                       evaluate<IsSinh>(cpp::get<1>(halves)));
#endif
  } else {
    using D = cpp::simd<double, N>;
    constexpr uint32_t LIMIT = IsSinh ? 0x3da0'0000U : TINY;
    auto regular = (abs > LIMIT) & (abs < 0x42b4'0000U);
    if (cpp::any_of(regular)) {
      F input = IsSinh ? x : cpp::bit_cast<F>(abs);
      D xd = cpp::simd_cast<double>(regular ? input : F(0.0f));
      result =
          regular ? cpp::simd_cast<float>(exp_pm_eval<IsSinh>(xd)) : result;
    }
    if constexpr (IsSinh) {
      auto small = ~direct & (abs <= LIMIT);
      if (cpp::any_of(small)) {
        result = small ? sinh_small(small ? x : F(0.0f)) : result;
      }
    }
    if (LIBC_UNLIKELY(cpp::any_of(large)))
      result = large ? overflow_or_nan<IsSinh, N>(bits, abs) : result;
    return result;
  }
}

} // namespace sinhfcoshf_internal
} // namespace mathvec
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MATHVEC_SINHFCOSHF_UTILS_H
