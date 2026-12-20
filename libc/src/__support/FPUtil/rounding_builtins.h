//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware rounding capability traits and leaf builtin wrappers.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_FPUTIL_ROUNDING_BUILTINS_H
#define LLVM_LIBC_SRC___SUPPORT_FPUTIL_ROUNDING_BUILTINS_H

#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/optimization.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/__support/macros/properties/compiler.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/macros/properties/types.h"

#if defined(LIBC_COMPILER_IS_MSVC) && !__has_builtin(__builtin_elementwise_ceil)
#if (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC)) &&           \
    (defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT) ||                                 \
     defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE))
#include <arm64_neon.h>
#elif defined(LIBC_TARGET_ARCH_IS_X86) && defined(LIBC_TARGET_CPU_HAS_SSE4_1)
#include <immintrin.h>
#endif // MSVC target arch
#endif // MSVC rounding intrinsics

namespace LIBC_NAMESPACE_DECL {
namespace fputil {

// Hardware rounding capability traits.
// Prefer __builtin_elementwise_* on Clang (lowers to inline hardware
// instructions even under -ffp-model=strict and natively supports _Float16);
// fall back to target intrinsics on MSVC and standard __builtin_* on GCC where
// hardware lowering is guaranteed without -fno-math-errno.
template <typename T>
LIBC_INLINE_VAR constexpr bool HAS_CEIL_FLOOR_TRUNC = false;
template <typename T> LIBC_INLINE_VAR constexpr bool HAS_RINT = false;
template <typename T> LIBC_INLINE_VAR constexpr bool HAS_NEARBYINT = false;
template <typename T> LIBC_INLINE_VAR constexpr bool HAS_ROUNDEVEN = false;
template <typename T> LIBC_INLINE_VAR constexpr bool HAS_ROUND = false;

namespace internal {

template <typename T> T hardware_ceil(T) = delete;
template <typename T> T hardware_floor(T) = delete;
template <typename T> T hardware_trunc(T) = delete;
template <typename T> T hardware_rint(T) = delete;
template <typename T> T hardware_nearbyint(T) = delete;
template <typename T> T hardware_roundeven(T) = delete;
template <typename T> T hardware_round(T) = delete;

} // namespace internal

// --- ceil / floor / trunc ---------------------------------------------------
#if defined(LIBC_TYPES_HAS_FLOAT16) &&                                         \
    defined(LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_HALF) &&                      \
    ((__has_builtin(__builtin_elementwise_ceil) &&                             \
      __has_builtin(__builtin_elementwise_floor) &&                            \
      __has_builtin(__builtin_elementwise_trunc)) ||                           \
     (__has_builtin(__builtin_ceilf16) && __has_builtin(__builtin_floorf16) && \
      __has_builtin(__builtin_truncf16) &&                                     \
      !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)))
template <> LIBC_INLINE_VAR constexpr bool HAS_CEIL_FLOOR_TRUNC<float16> = true;

namespace internal {
LIBC_INLINE float16 hardware_ceil(float16 x) {
#if __has_builtin(__builtin_elementwise_ceil)
  return __builtin_elementwise_ceil(x);
#else
  return __builtin_ceilf16(x);
#endif // __builtin_elementwise_ceil
}

LIBC_INLINE float16 hardware_floor(float16 x) {
#if __has_builtin(__builtin_elementwise_floor)
  return __builtin_elementwise_floor(x);
#else
  return __builtin_floorf16(x);
#endif // __builtin_elementwise_floor
}

LIBC_INLINE float16 hardware_trunc(float16 x) {
#if __has_builtin(__builtin_elementwise_trunc)
  return __builtin_elementwise_trunc(x);
#else
  return __builtin_truncf16(x);
#endif // __builtin_elementwise_trunc
}
} // namespace internal
#endif // hardware ceil/floor/trunc (float16)

#if (defined(LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_FLOAT) &&                    \
     ((__has_builtin(__builtin_elementwise_ceil) &&                            \
       __has_builtin(__builtin_elementwise_floor) &&                           \
       __has_builtin(__builtin_elementwise_trunc)) ||                          \
      (defined(LIBC_COMPILER_IS_MSVC) &&                                       \
       (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||         \
        defined(LIBC_TARGET_ARCH_IS_X86))) ||                                  \
      (defined(LIBC_COMPILER_IS_GCC) &&                                        \
       !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)))) ||                       \
    (defined(LIBC_TARGET_ARCH_IS_ANY_RISCV) &&                                 \
     defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT) &&                                 \
     __has_builtin(__builtin_elementwise_ceil) &&                              \
     __has_builtin(__builtin_elementwise_floor) &&                             \
     __has_builtin(__builtin_elementwise_trunc))
template <> LIBC_INLINE_VAR constexpr bool HAS_CEIL_FLOOR_TRUNC<float> = true;

namespace internal {
LIBC_INLINE float hardware_ceil(float x) {
#if __has_builtin(__builtin_elementwise_ceil)
  return __builtin_elementwise_ceil(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vrndp_f32(vdup_n_f32(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128 xmm = _mm_set_ss(x);
  return _mm_cvtss_f32(
      _mm_round_ss(xmm, xmm, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC));
#else
  return __builtin_ceilf(x);
#endif // hardware_ceil(float) backend
}

LIBC_INLINE float hardware_floor(float x) {
#if __has_builtin(__builtin_elementwise_floor)
  return __builtin_elementwise_floor(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vrndm_f32(vdup_n_f32(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128 xmm = _mm_set_ss(x);
  return _mm_cvtss_f32(
      _mm_round_ss(xmm, xmm, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#else
  return __builtin_floorf(x);
#endif // hardware_floor(float) backend
}

LIBC_INLINE float hardware_trunc(float x) {
#if __has_builtin(__builtin_elementwise_trunc)
  return __builtin_elementwise_trunc(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vrnd_f32(vdup_n_f32(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128 xmm = _mm_set_ss(x);
  return _mm_cvtss_f32(
      _mm_round_ss(xmm, xmm, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#else
  return __builtin_truncf(x);
#endif // hardware_trunc(float) backend
}
} // namespace internal
#endif // hardware ceil/floor/trunc (float)

#if (defined(LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_DOUBLE) &&                   \
     ((__has_builtin(__builtin_elementwise_ceil) &&                            \
       __has_builtin(__builtin_elementwise_floor) &&                           \
       __has_builtin(__builtin_elementwise_trunc)) ||                          \
      (defined(LIBC_COMPILER_IS_MSVC) &&                                       \
       (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||         \
        defined(LIBC_TARGET_ARCH_IS_X86))) ||                                  \
      (defined(LIBC_COMPILER_IS_GCC) &&                                        \
       !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)))) ||                       \
    (defined(LIBC_TARGET_ARCH_IS_RISCV64) &&                                   \
     defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE) &&                                \
     __has_builtin(__builtin_elementwise_ceil) &&                              \
     __has_builtin(__builtin_elementwise_floor) &&                             \
     __has_builtin(__builtin_elementwise_trunc))
template <> LIBC_INLINE_VAR constexpr bool HAS_CEIL_FLOOR_TRUNC<double> = true;

namespace internal {
LIBC_INLINE double hardware_ceil(double x) {
#if __has_builtin(__builtin_elementwise_ceil)
  return __builtin_elementwise_ceil(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vrndp_f64(vdup_n_f64(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128d xmm = _mm_set_sd(x);
  return _mm_cvtsd_f64(
      _mm_round_sd(xmm, xmm, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC));
#else
  return __builtin_ceil(x);
#endif // hardware_ceil(double) backend
}

LIBC_INLINE double hardware_floor(double x) {
#if __has_builtin(__builtin_elementwise_floor)
  return __builtin_elementwise_floor(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vrndm_f64(vdup_n_f64(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128d xmm = _mm_set_sd(x);
  return _mm_cvtsd_f64(
      _mm_round_sd(xmm, xmm, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#else
  return __builtin_floor(x);
#endif // hardware_floor(double) backend
}

LIBC_INLINE double hardware_trunc(double x) {
#if __has_builtin(__builtin_elementwise_trunc)
  return __builtin_elementwise_trunc(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vrnd_f64(vdup_n_f64(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128d xmm = _mm_set_sd(x);
  return _mm_cvtsd_f64(
      _mm_round_sd(xmm, xmm, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#else
  return __builtin_trunc(x);
#endif // hardware_trunc(double) backend
}
} // namespace internal
#endif // hardware ceil/floor/trunc (double)

// --- rint -------------------------------------------------------------------
#if defined(LIBC_TYPES_HAS_FLOAT16) &&                                         \
    defined(LIBC_TARGET_CPU_HAS_RINT_HALF) &&                                  \
    (__has_builtin(__builtin_elementwise_rint) ||                              \
     (__has_builtin(__builtin_rintf16) &&                                      \
      !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)))
template <> LIBC_INLINE_VAR constexpr bool HAS_RINT<float16> = true;

namespace internal {
LIBC_INLINE float16 hardware_rint(float16 x) {
#if __has_builtin(__builtin_elementwise_rint)
  return __builtin_elementwise_rint(x);
#else
  return __builtin_rintf16(x);
#endif // __builtin_elementwise_rint
}
} // namespace internal
#endif // hardware rint (float16)

#if (defined(LIBC_TARGET_CPU_HAS_RINT_FLOAT) &&                                \
     (__has_builtin(__builtin_elementwise_rint) ||                             \
      (defined(LIBC_COMPILER_IS_MSVC) &&                                       \
       (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||         \
        defined(LIBC_TARGET_ARCH_IS_X86))) ||                                  \
      (defined(LIBC_COMPILER_IS_GCC) &&                                        \
       !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH) &&                          \
       !defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC)))) ||                         \
    (defined(LIBC_TARGET_ARCH_IS_ANY_RISCV) &&                                 \
     defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT) &&                                 \
     __has_builtin(__builtin_elementwise_rint))
template <> LIBC_INLINE_VAR constexpr bool HAS_RINT<float> = true;

namespace internal {
LIBC_INLINE float hardware_rint(float x) {
#if __has_builtin(__builtin_elementwise_rint)
  return __builtin_elementwise_rint(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vrndx_f32(vdup_n_f32(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128 xmm = _mm_set_ss(x);
  return _mm_cvtss_f32(_mm_round_ss(xmm, xmm, _MM_FROUND_RINT));
#else
  return __builtin_rintf(x);
#endif // hardware_rint(float) backend
}
} // namespace internal
#endif // hardware rint (float)

#if (defined(LIBC_TARGET_CPU_HAS_RINT_DOUBLE) &&                               \
     (__has_builtin(__builtin_elementwise_rint) ||                             \
      (defined(LIBC_COMPILER_IS_MSVC) &&                                       \
       (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||         \
        defined(LIBC_TARGET_ARCH_IS_X86))) ||                                  \
      (defined(LIBC_COMPILER_IS_GCC) &&                                        \
       !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH) &&                          \
       !defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC)))) ||                         \
    (defined(LIBC_TARGET_ARCH_IS_RISCV64) &&                                   \
     defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE) &&                                \
     __has_builtin(__builtin_elementwise_rint))
template <> LIBC_INLINE_VAR constexpr bool HAS_RINT<double> = true;

namespace internal {
LIBC_INLINE double hardware_rint(double x) {
#if __has_builtin(__builtin_elementwise_rint)
  return __builtin_elementwise_rint(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vrndx_f64(vdup_n_f64(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128d xmm = _mm_set_sd(x);
  return _mm_cvtsd_f64(_mm_round_sd(xmm, xmm, _MM_FROUND_RINT));
#else
  return __builtin_rint(x);
#endif // hardware_rint(double) backend
}
} // namespace internal
#endif // hardware rint (double)

// --- nearbyint --------------------------------------------------------------
#if defined(LIBC_TYPES_HAS_FLOAT16) &&                                         \
    defined(LIBC_TARGET_CPU_HAS_NEARBYINT_HALF) &&                             \
    (__has_builtin(__builtin_elementwise_nearbyint) ||                         \
     __has_builtin(__builtin_nearbyintf16))
template <> LIBC_INLINE_VAR constexpr bool HAS_NEARBYINT<float16> = true;

namespace internal {
LIBC_INLINE float16 hardware_nearbyint(float16 x) {
#if __has_builtin(__builtin_elementwise_nearbyint)
  return __builtin_elementwise_nearbyint(x);
#else
  return __builtin_nearbyintf16(x);
#endif // __builtin_elementwise_nearbyint
}
} // namespace internal
#endif // hardware nearbyint (float16)

#if defined(LIBC_TARGET_CPU_HAS_NEARBYINT_FLOAT) &&                            \
    (__has_builtin(__builtin_elementwise_nearbyint) ||                         \
     (defined(LIBC_COMPILER_IS_MSVC) &&                                        \
      (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||          \
       defined(LIBC_TARGET_ARCH_IS_X86))) ||                                   \
     defined(LIBC_COMPILER_IS_GCC))
template <> LIBC_INLINE_VAR constexpr bool HAS_NEARBYINT<float> = true;

namespace internal {
LIBC_INLINE float hardware_nearbyint(float x) {
#if __has_builtin(__builtin_elementwise_nearbyint)
  return __builtin_elementwise_nearbyint(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vrndi_f32(vdup_n_f32(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128 xmm = _mm_set_ss(x);
  return _mm_cvtss_f32(_mm_round_ss(xmm, xmm, _MM_FROUND_NEARBYINT));
#else
  return __builtin_nearbyintf(x);
#endif // hardware_nearbyint(float) backend
}
} // namespace internal
#endif // hardware nearbyint (float)

#if defined(LIBC_TARGET_CPU_HAS_NEARBYINT_DOUBLE) &&                           \
    (__has_builtin(__builtin_elementwise_nearbyint) ||                         \
     (defined(LIBC_COMPILER_IS_MSVC) &&                                        \
      (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||          \
       defined(LIBC_TARGET_ARCH_IS_X86))) ||                                   \
     defined(LIBC_COMPILER_IS_GCC))
template <> LIBC_INLINE_VAR constexpr bool HAS_NEARBYINT<double> = true;

namespace internal {
LIBC_INLINE double hardware_nearbyint(double x) {
#if __has_builtin(__builtin_elementwise_nearbyint)
  return __builtin_elementwise_nearbyint(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vrndi_f64(vdup_n_f64(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128d xmm = _mm_set_sd(x);
  return _mm_cvtsd_f64(_mm_round_sd(xmm, xmm, _MM_FROUND_NEARBYINT));
#else
  return __builtin_nearbyint(x);
#endif // hardware_nearbyint(double) backend
}
} // namespace internal
#endif // hardware nearbyint (double)

// --- roundeven --------------------------------------------------------------
#if defined(LIBC_TYPES_HAS_FLOAT16) &&                                         \
    defined(LIBC_TARGET_CPU_HAS_ROUNDEVEN_HALF) &&                             \
    (__has_builtin(__builtin_elementwise_roundeven) ||                         \
     (__has_builtin(__builtin_roundevenf16) &&                                 \
      !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)))
template <> LIBC_INLINE_VAR constexpr bool HAS_ROUNDEVEN<float16> = true;

namespace internal {
LIBC_INLINE float16 hardware_roundeven(float16 x) {
#if __has_builtin(__builtin_elementwise_roundeven)
  return __builtin_elementwise_roundeven(x);
#else
  return __builtin_roundevenf16(x);
#endif // __builtin_elementwise_roundeven
}
} // namespace internal
#endif // hardware roundeven (float16)

#if defined(LIBC_TARGET_CPU_HAS_ROUNDEVEN_FLOAT) &&                            \
    ((defined(LIBC_TARGET_ARCH_IS_X86) && !defined(__AVX__) &&                 \
      !defined(LIBC_COMPILER_IS_MSVC)) ||                                      \
     __has_builtin(__builtin_elementwise_roundeven) ||                         \
     (defined(LIBC_COMPILER_IS_MSVC) &&                                        \
      (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||          \
       defined(LIBC_TARGET_ARCH_IS_X86))) ||                                   \
     (__has_builtin(__builtin_roundevenf) &&                                   \
      !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)))
template <> LIBC_INLINE_VAR constexpr bool HAS_ROUNDEVEN<float> = true;

namespace internal {
LIBC_INLINE float hardware_roundeven(float x) {
#if defined(LIBC_TARGET_ARCH_IS_X86) && !defined(__AVX__) &&                   \
    !defined(LIBC_COMPILER_IS_MSVC)
  // Legacy SSE4.1 `roundss` is a 2-operand instruction that preserves the
  // upper lanes of the destination XMM register. Without AVX, allocating a
  // different destination register introduces a false dependency on its prior
  // value (https://github.com/llvm/llvm-project/issues/230589). Using `"+x"`
  // ties source and destination to the same register; imm8 = 0x08 selects
  // round-to-nearest-even with FE_INEXACT suppressed.
  asm("roundss $8, %0, %0" : "+x"(x));
  return x;
#elif __has_builtin(__builtin_elementwise_roundeven)
  return __builtin_elementwise_roundeven(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vrndn_f32(vdup_n_f32(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128 xmm = _mm_set_ss(x);
  return _mm_cvtss_f32(
      _mm_round_ss(xmm, xmm, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
  return __builtin_roundevenf(x);
#endif // hardware_roundeven(float) backend
}
} // namespace internal
#endif // hardware roundeven (float)

#if defined(LIBC_TARGET_CPU_HAS_ROUNDEVEN_DOUBLE) &&                           \
    ((defined(LIBC_TARGET_ARCH_IS_X86) && !defined(__AVX__) &&                 \
      !defined(LIBC_COMPILER_IS_MSVC)) ||                                      \
     __has_builtin(__builtin_elementwise_roundeven) ||                         \
     (defined(LIBC_COMPILER_IS_MSVC) &&                                        \
      (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||          \
       defined(LIBC_TARGET_ARCH_IS_X86))) ||                                   \
     (__has_builtin(__builtin_roundeven) &&                                    \
      !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)))
template <> LIBC_INLINE_VAR constexpr bool HAS_ROUNDEVEN<double> = true;

namespace internal {
LIBC_INLINE double hardware_roundeven(double x) {
#if defined(LIBC_TARGET_ARCH_IS_X86) && !defined(__AVX__) &&                   \
    !defined(LIBC_COMPILER_IS_MSVC)
  // See the comment in hardware_roundeven(float) above (LLVM issue #230589).
  asm("roundsd $8, %0, %0" : "+x"(x));
  return x;
#elif __has_builtin(__builtin_elementwise_roundeven)
  return __builtin_elementwise_roundeven(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vrndn_f64(vdup_n_f64(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128d xmm = _mm_set_sd(x);
  return _mm_cvtsd_f64(
      _mm_round_sd(xmm, xmm, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
  return __builtin_roundeven(x);
#endif // hardware_roundeven(double) backend
}
} // namespace internal
#endif // hardware roundeven (double)

// --- round (ties away from zero) --------------------------------------------
// On x86 SSE4.1 / AVX-512 FP16, Clang's round expansion is only correct in
// FE_TONEAREST (see https://github.com/llvm/llvm-project/issues/140252).
#if defined(LIBC_TYPES_HAS_FLOAT16) &&                                         \
    (((defined(LIBC_TARGET_CPU_HAS_ROUND_HALF) ||                              \
       (defined(LIBC_TARGET_CPU_HAS_AVX512FP16) &&                             \
        defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY))) &&                  \
      __has_builtin(__builtin_elementwise_round)) ||                           \
     (defined(LIBC_TARGET_CPU_HAS_ROUND_HALF) &&                               \
      __has_builtin(__builtin_roundf16) &&                                     \
      !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)))
template <> LIBC_INLINE_VAR constexpr bool HAS_ROUND<float16> = true;

namespace internal {
LIBC_INLINE float16 hardware_round(float16 x) {
#if __has_builtin(__builtin_elementwise_round)
  return __builtin_elementwise_round(x);
#else
  return __builtin_roundf16(x);
#endif // __builtin_elementwise_round
}
} // namespace internal
#endif // hardware round (float16)

#if ((defined(LIBC_TARGET_CPU_HAS_ROUND_FLOAT) ||                              \
      (defined(LIBC_TARGET_CPU_HAS_SSE4_1) &&                                  \
       defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)) ||                    \
      (defined(LIBC_TARGET_ARCH_IS_ANY_RISCV) &&                               \
       defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT))) &&                             \
     __has_builtin(__builtin_elementwise_round)) ||                            \
    (defined(LIBC_TARGET_CPU_HAS_ROUND_FLOAT) &&                               \
     ((defined(LIBC_COMPILER_IS_MSVC) &&                                       \
       (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))) ||       \
      (defined(LIBC_COMPILER_IS_GCC) &&                                        \
       !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH))))
template <> LIBC_INLINE_VAR constexpr bool HAS_ROUND<float> = true;

namespace internal {
LIBC_INLINE float hardware_round(float x) {
#if __has_builtin(__builtin_elementwise_round)
  return __builtin_elementwise_round(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vrnda_f32(vdup_n_f32(x)), 0);
#else
  return __builtin_roundf(x);
#endif // hardware_round(float) backend
}
} // namespace internal
#endif // hardware round (float)

#if ((defined(LIBC_TARGET_CPU_HAS_ROUND_DOUBLE) ||                             \
      (defined(LIBC_TARGET_CPU_HAS_SSE4_1) &&                                  \
       defined(LIBC_MATH_HAS_ASSUME_ROUND_NEAREST_ONLY)) ||                    \
      (defined(LIBC_TARGET_ARCH_IS_RISCV64) &&                                 \
       defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE))) &&                            \
     __has_builtin(__builtin_elementwise_round)) ||                            \
    (defined(LIBC_TARGET_CPU_HAS_ROUND_DOUBLE) &&                              \
     ((defined(LIBC_COMPILER_IS_MSVC) &&                                       \
       (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))) ||       \
      (defined(LIBC_COMPILER_IS_GCC) &&                                        \
       !defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH))))
template <> LIBC_INLINE_VAR constexpr bool HAS_ROUND<double> = true;

namespace internal {
LIBC_INLINE double hardware_round(double x) {
#if __has_builtin(__builtin_elementwise_round)
  return __builtin_elementwise_round(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vrnda_f64(vdup_n_f64(x)), 0);
#else
  return __builtin_round(x);
#endif // hardware_round(double) backend
}
} // namespace internal
#endif // hardware round (double)

} // namespace fputil
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_FPUTIL_ROUNDING_BUILTINS_H
