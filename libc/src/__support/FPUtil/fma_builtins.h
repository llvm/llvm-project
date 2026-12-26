//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware FMA capability traits and leaf builtin wrappers.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_FPUTIL_FMA_BUILTINS_H
#define LLVM_LIBC_SRC___SUPPORT_FPUTIL_FMA_BUILTINS_H

#include "src/__support/macros/attributes.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/__support/macros/properties/compiler.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/macros/properties/types.h"

#if (defined(LIBC_TARGET_CPU_HAS_FMA_FLOAT) ||                                 \
     defined(LIBC_TARGET_CPU_HAS_FMA_DOUBLE)) &&                               \
    !__has_builtin(__builtin_elementwise_fma) &&                               \
    defined(LIBC_COMPILER_IS_MSVC)
#if defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC)
#include <arm64_neon.h>
#elif defined(LIBC_TARGET_ARCH_IS_X86)
#include <immintrin.h>
#endif // MSVC target arch
#endif // MSVC FMA intrinsics

namespace LIBC_NAMESPACE_DECL {
namespace fputil {

template <typename T> LIBC_INLINE_VAR constexpr bool HAS_FMA = false;

#if defined(LIBC_TYPES_HAS_FLOAT16) &&                                         \
    defined(LIBC_TARGET_CPU_HAS_FMA_HALF) &&                                   \
    (__has_builtin(__builtin_elementwise_fma) ||                               \
     __has_builtin(__builtin_fmaf16))
template <> LIBC_INLINE_VAR constexpr bool HAS_FMA<float16> = true;
#endif // LIBC_TYPES_HAS_FLOAT16 && LIBC_TARGET_CPU_HAS_FMA_HALF

#ifdef LIBC_TARGET_CPU_HAS_FMA_FLOAT
template <> LIBC_INLINE_VAR constexpr bool HAS_FMA<float> = true;
#endif // LIBC_TARGET_CPU_HAS_FMA_FLOAT

#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
template <> LIBC_INLINE_VAR constexpr bool HAS_FMA<double> = true;
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE

namespace internal {

template <typename T> T hardware_fma(T, T, T) = delete;
template <typename T> T hardware_fms(T, T, T) = delete;
template <typename T> T hardware_fnma(T, T, T) = delete;

#if defined(LIBC_TYPES_HAS_FLOAT16) &&                                         \
    defined(LIBC_TARGET_CPU_HAS_FMA_HALF) &&                                   \
    (__has_builtin(__builtin_elementwise_fma) ||                               \
     __has_builtin(__builtin_fmaf16))
LIBC_ALWAYS_INLINE float16 hardware_fma(float16 x, float16 y, float16 z) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(x, y, z);
#else
  return __builtin_fmaf16(x, y, z);
#endif // __builtin_elementwise_fma
}

LIBC_ALWAYS_INLINE float16 hardware_fms(float16 x, float16 y, float16 z) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(x, y, -z);
#else
  return __builtin_fmaf16(x, y, -z);
#endif // __builtin_elementwise_fma
}

LIBC_ALWAYS_INLINE float16 hardware_fnma(float16 x, float16 y, float16 z) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(-x, y, z);
#else
  return __builtin_fmaf16(-x, y, z);
#endif // __builtin_elementwise_fma
}
#endif // LIBC_TYPES_HAS_FLOAT16 && LIBC_TARGET_CPU_HAS_FMA_HALF

#ifdef LIBC_TARGET_CPU_HAS_FMA_FLOAT
LIBC_ALWAYS_INLINE float hardware_fma(float x, float y, float z) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(x, y, z);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vfma_f32(vdup_n_f32(z), vdup_n_f32(x), vdup_n_f32(y)),
                       0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  return _mm_cvtss_f32(
      _mm_fmadd_ss(_mm_set_ss(x), _mm_set_ss(y), _mm_set_ss(z)));
#else
  return __builtin_fmaf(x, y, z);
#endif // hardware_fma(float) backend
}

LIBC_ALWAYS_INLINE float hardware_fms(float x, float y, float z) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(x, y, -z);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vfma_f32(vdup_n_f32(-z), vdup_n_f32(x), vdup_n_f32(y)),
                       0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  return _mm_cvtss_f32(
      _mm_fmsub_ss(_mm_set_ss(x), _mm_set_ss(y), _mm_set_ss(z)));
#else
  return __builtin_fmaf(x, y, -z);
#endif // hardware_fms(float) backend
}

LIBC_ALWAYS_INLINE float hardware_fnma(float x, float y, float z) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(-x, y, z);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vfms_f32(vdup_n_f32(z), vdup_n_f32(x), vdup_n_f32(y)),
                       0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  return _mm_cvtss_f32(
      _mm_fnmadd_ss(_mm_set_ss(x), _mm_set_ss(y), _mm_set_ss(z)));
#else
  return __builtin_fmaf(-x, y, z);
#endif // hardware_fnma(float) backend
}
#endif // LIBC_TARGET_CPU_HAS_FMA_FLOAT

#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
LIBC_ALWAYS_INLINE double hardware_fma(double x, double y, double z) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(x, y, z);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vfma_f64(vdup_n_f64(z), vdup_n_f64(x), vdup_n_f64(y)),
                       0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  return _mm_cvtsd_f64(
      _mm_fmadd_sd(_mm_set_sd(x), _mm_set_sd(y), _mm_set_sd(z)));
#else
  return __builtin_fma(x, y, z);
#endif // hardware_fma(double) backend
}

LIBC_ALWAYS_INLINE double hardware_fms(double x, double y, double z) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(x, y, -z);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vfma_f64(vdup_n_f64(-z), vdup_n_f64(x), vdup_n_f64(y)),
                       0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  return _mm_cvtsd_f64(
      _mm_fmsub_sd(_mm_set_sd(x), _mm_set_sd(y), _mm_set_sd(z)));
#else
  return __builtin_fma(x, y, -z);
#endif // hardware_fms(double) backend
}

LIBC_ALWAYS_INLINE double hardware_fnma(double x, double y, double z) {
#if __has_builtin(__builtin_elementwise_fma)
  return __builtin_elementwise_fma(-x, y, z);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vfms_f64(vdup_n_f64(z), vdup_n_f64(x), vdup_n_f64(y)),
                       0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  return _mm_cvtsd_f64(
      _mm_fnmadd_sd(_mm_set_sd(x), _mm_set_sd(y), _mm_set_sd(z)));
#else
  return __builtin_fma(-x, y, z);
#endif // hardware_fnma(double) backend
}
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE

} // namespace internal
} // namespace fputil
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_FPUTIL_FMA_BUILTINS_H
