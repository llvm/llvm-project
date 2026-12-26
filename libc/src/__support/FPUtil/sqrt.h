//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Square root of IEEE 754 floating-point numbers.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_FPUTIL_SQRT_H
#define LLVM_LIBC_SRC___SUPPORT_FPUTIL_SQRT_H

#include "src/__support/CPP/type_traits.h"
#include "src/__support/FPUtil/generic/sqrt.h"
#include "src/__support/common.h"
#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/__support/macros/properties/compiler.h"
#include "src/__support/macros/properties/cpu_features.h"
#include "src/__support/macros/properties/types.h"

#if (defined(LIBC_TARGET_CPU_HAS_SQRT_FLOAT) ||                                \
     defined(LIBC_TARGET_CPU_HAS_SQRT_DOUBLE)) &&                              \
    !__has_builtin(__builtin_elementwise_sqrt) &&                              \
    defined(LIBC_COMPILER_IS_MSVC)
#if defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC)
#include <arm64_neon.h>
#elif defined(LIBC_TARGET_ARCH_IS_X86)
#include <immintrin.h>
#endif // MSVC target arch
#endif // MSVC sqrt intrinsics

namespace LIBC_NAMESPACE_DECL {
namespace fputil {

template <typename T> LIBC_INLINE_VAR constexpr bool HAS_SQRT = false;

// Hardware sqrt wrappers are kept out of the constexpr specializations below
// because inline assembly is not allowed in a constexpr function before C++20.
#if defined(LIBC_TYPES_HAS_FLOAT16) &&                                         \
    defined(LIBC_TARGET_CPU_HAS_SQRT_HALF) &&                                  \
    __has_builtin(__builtin_elementwise_sqrt)
template <> LIBC_INLINE_VAR constexpr bool HAS_SQRT<float16> = true;

namespace internal {
LIBC_INLINE float16 hardware_sqrt(float16 x) {
  return __builtin_elementwise_sqrt(x);
}
} // namespace internal

template <>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT float16 sqrt<float16>(float16 x) {
  if (cpp::is_constant_evaluated())
    return generic::sqrt<float16>(x);
  return internal::hardware_sqrt(x);
}
#endif // hardware sqrt (float16)

#if defined(LIBC_TARGET_CPU_HAS_SQRT_FLOAT) &&                                 \
    (__has_builtin(__builtin_elementwise_sqrt) ||                              \
     (defined(LIBC_COMPILER_IS_MSVC) &&                                        \
      (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||          \
       defined(LIBC_TARGET_ARCH_IS_X86))) ||                                   \
     (!defined(LIBC_COMPILER_IS_MSVC) &&                                       \
      (defined(LIBC_TARGET_ARCH_IS_X86) ||                                     \
       defined(LIBC_TARGET_ARCH_IS_AARCH64) ||                                 \
       defined(LIBC_TARGET_ARCH_IS_ARM) ||                                     \
       defined(LIBC_TARGET_ARCH_IS_ANY_RISCV) ||                               \
       defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH) ||                           \
       defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC) ||                             \
       defined(LIBC_TARGET_ARCH_IS_S390X))))
template <> LIBC_INLINE_VAR constexpr bool HAS_SQRT<float> = true;

namespace internal {
LIBC_INLINE float hardware_sqrt(float x) {
#if __has_builtin(__builtin_elementwise_sqrt)
  return __builtin_elementwise_sqrt(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f32(vsqrt_f32(vdup_n_f32(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)));
#elif defined(LIBC_TARGET_ARCH_IS_X86)
  float result;
  asm("sqrtss %x1, %x0" : "=x"(result) : "x"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_AARCH64)
  float result;
  asm("fsqrt %s0, %s1\n\t" : "=w"(result) : "w"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_ARM)
  float result;
  asm("vsqrt.f32 %0, %1\n\t" : "=w"(result) : "w"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_ANY_RISCV) ||                                \
    defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)
  float result;
  asm("fsqrt.s %0, %1\n\t" : "=f"(result) : "f"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC)
  float result;
  asm("fsqrts %0, %1" : "=f"(result) : "f"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_S390X)
  float result;
  asm("sqebr %0, %1" : "=f"(result) : "f"(x));
  return result;
#endif // hardware_sqrt(float) backend
}
} // namespace internal

template <> LIBC_INLINE LIBC_CONSTEXPR_DEFAULT float sqrt<float>(float x) {
  if (cpp::is_constant_evaluated())
    return generic::sqrt<float>(x);
  return internal::hardware_sqrt(x);
}
#endif // hardware sqrt (float)

#if defined(LIBC_TARGET_CPU_HAS_SQRT_DOUBLE) &&                                \
    (__has_builtin(__builtin_elementwise_sqrt) ||                              \
     (defined(LIBC_COMPILER_IS_MSVC) &&                                        \
      (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||          \
       defined(LIBC_TARGET_ARCH_IS_X86))) ||                                   \
     (!defined(LIBC_COMPILER_IS_MSVC) &&                                       \
      (defined(LIBC_TARGET_ARCH_IS_X86) ||                                     \
       defined(LIBC_TARGET_ARCH_IS_AARCH64) ||                                 \
       defined(LIBC_TARGET_ARCH_IS_ARM) ||                                     \
       defined(LIBC_TARGET_ARCH_IS_ANY_RISCV) ||                               \
       defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH) ||                           \
       defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC) ||                             \
       defined(LIBC_TARGET_ARCH_IS_S390X))))
template <> LIBC_INLINE_VAR constexpr bool HAS_SQRT<double> = true;

namespace internal {
LIBC_INLINE double hardware_sqrt(double x) {
#if __has_builtin(__builtin_elementwise_sqrt)
  return __builtin_elementwise_sqrt(x);
#elif defined(LIBC_COMPILER_IS_MSVC) &&                                        \
    (defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC))
  return vget_lane_f64(vsqrt_f64(vdup_n_f64(x)), 0);
#elif defined(LIBC_COMPILER_IS_MSVC) && defined(LIBC_TARGET_ARCH_IS_X86)
  __m128d xmm = _mm_set_sd(x);
  return _mm_cvtsd_f64(_mm_sqrt_sd(xmm, xmm));
#elif defined(LIBC_TARGET_ARCH_IS_X86)
  double result;
  asm("sqrtsd %x1, %x0" : "=x"(result) : "x"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_AARCH64)
  double result;
  asm("fsqrt %d0, %d1\n\t" : "=w"(result) : "w"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_ARM)
  double result;
  asm("vsqrt.f64 %P0, %P1\n\t" : "=w"(result) : "w"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_ANY_RISCV) ||                                \
    defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)
  double result;
  asm("fsqrt.d %0, %1\n\t" : "=f"(result) : "f"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC)
  double result;
  asm("fsqrt %0, %1" : "=f"(result) : "f"(x));
  return result;
#elif defined(LIBC_TARGET_ARCH_IS_S390X)
  double result;
  asm("sqdbr %0, %1" : "=f"(result) : "f"(x));
  return result;
#endif // hardware_sqrt(double) backend
}
} // namespace internal

template <> LIBC_INLINE LIBC_CONSTEXPR_DEFAULT double sqrt<double>(double x) {
  if (cpp::is_constant_evaluated())
    return generic::sqrt<double>(x);
  return internal::hardware_sqrt(x);
}

#if defined(LIBC_TYPES_LONG_DOUBLE_IS_FLOAT64) ||                              \
    (defined(LIBC_TYPES_LONG_DOUBLE_IS_X86_FLOAT80) &&                         \
     (__has_builtin(__builtin_elementwise_sqrt) ||                             \
      !defined(LIBC_COMPILER_IS_MSVC)))
template <> LIBC_INLINE_VAR constexpr bool HAS_SQRT<long double> = true;

namespace internal {
LIBC_INLINE long double hardware_sqrt(long double x) {
#if __has_builtin(__builtin_elementwise_sqrt)
  return __builtin_elementwise_sqrt(x);
#elif defined(LIBC_TYPES_LONG_DOUBLE_IS_FLOAT64)
  return static_cast<long double>(hardware_sqrt(static_cast<double>(x)));
#else
  asm("fsqrt" : "+t"(x));
  return x;
#endif // hardware_sqrt(long double) backend
}
} // namespace internal

template <>
LIBC_INLINE LIBC_CONSTEXPR_DEFAULT long double
sqrt<long double>(long double x) {
  if (cpp::is_constant_evaluated())
    return generic::sqrt<long double>(x);
  return internal::hardware_sqrt(x);
}
#endif // hardware sqrt (long double)
#endif // hardware sqrt (double)

} // namespace fputil
} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_FPUTIL_SQRT_H
