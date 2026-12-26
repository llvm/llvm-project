//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Target CPU feature definitions introspected from compiler macros.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIBC_SRC___SUPPORT_MACROS_PROPERTIES_CPU_FEATURES_H
#define LLVM_LIBC_SRC___SUPPORT_MACROS_PROPERTIES_CPU_FEATURES_H

#include "src/__support/macros/config.h"
#include "src/__support/macros/properties/architectures.h"
#include "src/__support/macros/properties/compiler.h"

// -----------------------------------------------------------------------------
// x86 / x86_64
// -----------------------------------------------------------------------------
#if defined(LIBC_TARGET_ARCH_IS_X86)

#if defined(__SSE2__) || defined(_M_X64) ||                                    \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define LIBC_TARGET_CPU_HAS_SSE2
#define LIBC_TARGET_CPU_HAS_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_SQRT_FLOAT
#define LIBC_TARGET_CPU_HAS_SQRT_DOUBLE
#if defined(__SSE2__)
#define LIBC_TARGET_CPU_GENERIC_VECTOR_SIZE_MAX 128
#endif // __SSE2__
#endif // SSE2

#if defined(__SSE4_1__) || defined(__AVX__)
#define LIBC_TARGET_CPU_HAS_SSE4_1
#if defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_FLOAT
#define LIBC_TARGET_CPU_HAS_RINT_FLOAT
#define LIBC_TARGET_CPU_HAS_NEARBYINT_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_FLOAT
#endif // LIBC_TARGET_CPU_HAS_FPU_FLOAT
#if defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_DOUBLE
#define LIBC_TARGET_CPU_HAS_RINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_NEARBYINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_DOUBLE
#endif // LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#endif // SSE4.1

#if defined(__SSE4_2__) || defined(__AVX__)
#define LIBC_TARGET_CPU_HAS_SSE4_2
#endif // SSE4.2

#if defined(__AVX__)
#define LIBC_TARGET_CPU_HAS_AVX
#ifndef LIBC_COMPILER_IS_MSVC
#undef LIBC_TARGET_CPU_GENERIC_VECTOR_SIZE_MAX
#define LIBC_TARGET_CPU_GENERIC_VECTOR_SIZE_MAX 256
#endif // !LIBC_COMPILER_IS_MSVC
#endif // __AVX__

#if defined(__AVX2__)
#define LIBC_TARGET_CPU_HAS_AVX2
#endif // __AVX2__

#if defined(__AVX512F__)
#define LIBC_TARGET_CPU_HAS_AVX512F
#ifndef LIBC_COMPILER_IS_MSVC
#undef LIBC_TARGET_CPU_GENERIC_VECTOR_SIZE_MAX
#define LIBC_TARGET_CPU_GENERIC_VECTOR_SIZE_MAX 512
#endif // !LIBC_COMPILER_IS_MSVC
#endif // __AVX512F__

#if defined(__AVX512BW__)
#define LIBC_TARGET_CPU_HAS_AVX512BW
#endif // __AVX512BW__

#if defined(__AVX512FP16__)
#define LIBC_TARGET_CPU_HAS_AVX512FP16
#define LIBC_TARGET_CPU_HAS_FLOAT16_CVT
#define LIBC_TARGET_CPU_HAS_FPU_HALF
#define LIBC_TARGET_CPU_HAS_SQRT_HALF
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_HALF
#define LIBC_TARGET_CPU_HAS_RINT_HALF
#define LIBC_TARGET_CPU_HAS_NEARBYINT_HALF
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_HALF
#endif // __AVX512FP16__

#if defined(__AVX512F__) || defined(__AVX2__)
#define LIBC_TARGET_CPU_HAS_GATHER
#endif // __AVX512F__ || __AVX2__

#if defined(__FMA__) || defined(__FMA4__) || defined(__AVX512F__) ||           \
    (defined(LIBC_COMPILER_IS_MSVC) && defined(__AVX2__))
#if defined(LIBC_TARGET_CPU_HAS_FPU_HALF)
#define LIBC_TARGET_CPU_HAS_FMA_HALF
#endif // LIBC_TARGET_CPU_HAS_FPU_HALF
#if defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT)
#define LIBC_TARGET_CPU_HAS_FMA_FLOAT
#endif // LIBC_TARGET_CPU_HAS_FPU_FLOAT
#if defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
#define LIBC_TARGET_CPU_HAS_FMA_DOUBLE
#endif // LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#endif // x86 FMA

#endif // LIBC_TARGET_ARCH_IS_X86

// -----------------------------------------------------------------------------
// ARM / AArch64
// -----------------------------------------------------------------------------
#if defined(LIBC_TARGET_ARCH_IS_ANY_ARM) || defined(_M_ARM64EC)

#if defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
#define LIBC_TARGET_CPU_HAS_FULLFP16
#endif // __ARM_FEATURE_FP16_SCALAR_ARITHMETIC

#if defined(__ARM_FEATURE_SVE)
#define LIBC_TARGET_CPU_HAS_SVE
#endif // __ARM_FEATURE_SVE

#if defined(__ARM_FEATURE_SVE2)
#define LIBC_TARGET_CPU_HAS_SVE2
#endif // __ARM_FEATURE_SVE2

// __ARM_FEATURE_MVE is a bitfield.
#if defined(__ARM_FEATURE_MVE)
#if (__ARM_FEATURE_MVE & 0x1)
#define LIBC_TARGET_CPU_HAS_MVE
#endif // LIBC_TARGET_CPU_HAS_MVE
#if (__ARM_FEATURE_MVE & 0x2)
#define LIBC_TARGET_CPU_HAS_MVE_FP
#endif // LIBC_TARGET_CPU_HAS_MVE_FP
#endif // __ARM_FEATURE_MVE

#if defined(__ARM_FEATURE_MOPS)
#define LIBC_TARGET_CPU_HAS_MOPS
#endif // __ARM_FEATURE_MOPS

#if defined(__ARM_FEATURE_UNALIGNED)
#define LIBC_TARGET_CPU_HAS_ARM_UNALIGNED
#endif // __ARM_FEATURE_UNALIGNED

#if defined(__ARM_FP)
// (__ARM_FP & 0x2) indicates hardware scalar FP16 <-> FP32 conversion support;
// native scalar FP16 arithmetic requires __ARM_FEATURE_FP16_SCALAR_ARITHMETIC.
#if (__ARM_FP & 0x2)
#define LIBC_TARGET_CPU_HAS_FLOAT16_CVT
#endif // (__ARM_FP & 0x2)
#if defined(LIBC_TARGET_CPU_HAS_FULLFP16)
#define LIBC_TARGET_CPU_HAS_ARM_FPU_HALF
#define LIBC_TARGET_CPU_HAS_FPU_HALF
#define LIBC_TARGET_CPU_HAS_SQRT_HALF
#ifndef LIBC_TARGET_CPU_HAS_FLOAT16_CVT
#define LIBC_TARGET_CPU_HAS_FLOAT16_CVT
#endif // !LIBC_TARGET_CPU_HAS_FLOAT16_CVT
#endif // LIBC_TARGET_CPU_HAS_ARM_FPU_HALF
#if (__ARM_FP & 0x4)
#define LIBC_TARGET_CPU_HAS_ARM_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_SQRT_FLOAT
#endif // LIBC_TARGET_CPU_HAS_ARM_FPU_FLOAT
#if (__ARM_FP & 0x8)
#define LIBC_TARGET_CPU_HAS_ARM_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_SQRT_DOUBLE
#endif // LIBC_TARGET_CPU_HAS_ARM_FPU_DOUBLE
#elif defined(_M_ARM64) || defined(_M_ARM64EC)
#define LIBC_TARGET_CPU_HAS_FLOAT16_CVT
#define LIBC_TARGET_CPU_HAS_ARM_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_SQRT_FLOAT
#define LIBC_TARGET_CPU_HAS_ARM_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_SQRT_DOUBLE
#endif // __ARM_FP

#if defined(__ARM_NEON) || defined(_M_ARM64) || defined(_M_ARM64EC)
#define LIBC_TARGET_CPU_HAS_ARM_NEON
#if defined(__ARM_NEON)
#define LIBC_TARGET_CPU_GENERIC_VECTOR_SIZE_MAX 512
#endif // __ARM_NEON
#endif // ARM NEON

#if defined(__ARM_FEATURE_FMA) || defined(_M_ARM64) || defined(_M_ARM64EC)
#if defined(LIBC_TARGET_CPU_HAS_FPU_HALF)
#define LIBC_TARGET_CPU_HAS_FMA_HALF
#endif // LIBC_TARGET_CPU_HAS_FPU_HALF
#if defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT)
#define LIBC_TARGET_CPU_HAS_FMA_FLOAT
#endif // LIBC_TARGET_CPU_HAS_FPU_FLOAT
#if defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
#define LIBC_TARGET_CPU_HAS_FMA_DOUBLE
#endif // LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#endif // ARM FMA

#if defined(LIBC_TARGET_ARCH_IS_AARCH64) || defined(_M_ARM64EC) ||             \
    defined(__ARM_FPV5__)
#if defined(LIBC_TARGET_CPU_HAS_FPU_HALF)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_HALF
#define LIBC_TARGET_CPU_HAS_RINT_HALF
#define LIBC_TARGET_CPU_HAS_NEARBYINT_HALF
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_HALF
#define LIBC_TARGET_CPU_HAS_ROUND_HALF
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_HALF
#endif // LIBC_TARGET_CPU_HAS_FPU_HALF
#if defined(LIBC_TARGET_CPU_HAS_FPU_FLOAT)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_FLOAT
#define LIBC_TARGET_CPU_HAS_RINT_FLOAT
#define LIBC_TARGET_CPU_HAS_NEARBYINT_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUND_FLOAT
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_FLOAT
#endif // LIBC_TARGET_CPU_HAS_FPU_FLOAT
#if defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_DOUBLE
#define LIBC_TARGET_CPU_HAS_RINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_NEARBYINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUND_DOUBLE
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_DOUBLE
#endif // LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#endif // AArch64 || _M_ARM64EC || __ARM_FPV5__

#endif // LIBC_TARGET_ARCH_IS_ANY_ARM || _M_ARM64EC

// -----------------------------------------------------------------------------
// RISC-V
// -----------------------------------------------------------------------------
#if defined(LIBC_TARGET_ARCH_IS_ANY_RISCV)

#if defined(__riscv_flen)
// https://github.com/riscv-non-isa/riscv-c-api-doc/blob/main/src/c-api.adoc
#if defined(__riscv_zfhmin) || defined(__riscv_zfh)
#define LIBC_TARGET_CPU_HAS_FLOAT16_CVT
#endif // __riscv_zfhmin || __riscv_zfh
#if defined(__riscv_zfh)
#define LIBC_TARGET_CPU_HAS_RISCV_FPU_HALF
#define LIBC_TARGET_CPU_HAS_FPU_HALF
#define LIBC_TARGET_CPU_HAS_SQRT_HALF
#define LIBC_TARGET_CPU_HAS_FMA_HALF
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_HALF
#if defined(__riscv_zfa)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_HALF
#define LIBC_TARGET_CPU_HAS_RINT_HALF
#define LIBC_TARGET_CPU_HAS_NEARBYINT_HALF
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_HALF
#define LIBC_TARGET_CPU_HAS_ROUND_HALF
#endif // __riscv_zfa
#endif // LIBC_TARGET_CPU_HAS_RISCV_FPU_HALF
#if (__riscv_flen >= 32)
#define LIBC_TARGET_CPU_HAS_RISCV_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_SQRT_FLOAT
#define LIBC_TARGET_CPU_HAS_FMA_FLOAT
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_FLOAT
#if defined(__riscv_zfa)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_FLOAT
#define LIBC_TARGET_CPU_HAS_RINT_FLOAT
#define LIBC_TARGET_CPU_HAS_NEARBYINT_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUND_FLOAT
#endif // __riscv_zfa
#endif // LIBC_TARGET_CPU_HAS_RISCV_FPU_FLOAT
#if (__riscv_flen >= 64)
#define LIBC_TARGET_CPU_HAS_RISCV_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_SQRT_DOUBLE
#define LIBC_TARGET_CPU_HAS_FMA_DOUBLE
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_DOUBLE
#if defined(__riscv_zfa)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_DOUBLE
#define LIBC_TARGET_CPU_HAS_RINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_NEARBYINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUND_DOUBLE
#endif // __riscv_zfa
#endif // LIBC_TARGET_CPU_HAS_RISCV_FPU_DOUBLE
#endif // __riscv_flen

#if defined(__riscv_v_min_vlen)
#define LIBC_TARGET_CPU_GENERIC_VECTOR_SIZE_MAX __riscv_v_min_vlen
#endif // __riscv_v_min_vlen

#endif // LIBC_TARGET_ARCH_IS_ANY_RISCV

// -----------------------------------------------------------------------------
// GPU (NVPTX, AMDGPU, SPIR-V)
// -----------------------------------------------------------------------------
#if defined(LIBC_TARGET_ARCH_IS_GPU)

#define LIBC_TARGET_CPU_HAS_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_SQRT_FLOAT
#define LIBC_TARGET_CPU_HAS_SQRT_DOUBLE
#define LIBC_TARGET_CPU_HAS_FMA_FLOAT
#define LIBC_TARGET_CPU_HAS_FMA_DOUBLE
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_FLOAT
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_DOUBLE
#define LIBC_TARGET_CPU_HAS_RINT_FLOAT
#define LIBC_TARGET_CPU_HAS_RINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_NEARBYINT_FLOAT
#define LIBC_TARGET_CPU_HAS_NEARBYINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUND_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUND_DOUBLE
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_FLOAT
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_DOUBLE
#define LIBC_TARGET_CPU_HAS_FLOAT16_CVT
#if (defined(__NVPTX__) && defined(__CUDA_ARCH__) &&                           \
     (__CUDA_ARCH__ >= 530)) ||                                                \
    (defined(__AMDGCN__) && defined(__amdgcn_processor__) &&                   \
     !defined(__GFX6__) && !defined(__GFX7__))
#define LIBC_TARGET_CPU_HAS_FPU_HALF
#define LIBC_TARGET_CPU_HAS_FMA_HALF
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_HALF
#define LIBC_TARGET_CPU_HAS_RINT_HALF
#define LIBC_TARGET_CPU_HAS_NEARBYINT_HALF
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_HALF
#define LIBC_TARGET_CPU_HAS_ROUND_HALF
#if defined(__AMDGCN__)
#define LIBC_TARGET_CPU_HAS_SQRT_HALF
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_HALF
#elif defined(__NVPTX__) && (__CUDA_ARCH__ >= 800)
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_HALF
#endif // GPU FP16 sqrt/fmax/fmin
#endif // GPU native FP16

#endif // LIBC_TARGET_ARCH_IS_GPU

// -----------------------------------------------------------------------------
// PowerPC
// -----------------------------------------------------------------------------
#if defined(LIBC_TARGET_ARCH_IS_ANY_POWERPC) && !defined(_SOFT_FLOAT) &&       \
    !defined(__NO_FPRS__)

#define LIBC_TARGET_CPU_HAS_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_FMA_FLOAT
#if !defined(_SOFT_DOUBLE)
#define LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_FMA_DOUBLE
#endif // !_SOFT_DOUBLE

#if defined(_ARCH_PPCSQ) || defined(_ARCH_PPC64) || defined(__VSX__)
#define LIBC_TARGET_CPU_HAS_SQRT_FLOAT
#if defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
#define LIBC_TARGET_CPU_HAS_SQRT_DOUBLE
#endif // LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#endif // PowerPC fsqrt

#if defined(_ARCH_PWR5X) || defined(__VSX__)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUND_FLOAT
#if defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUND_DOUBLE
#endif // LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#endif // PowerPC fri*

#if defined(__VSX__)
#define LIBC_TARGET_CPU_HAS_RINT_FLOAT
#if defined(LIBC_TARGET_CPU_HAS_FPU_DOUBLE)
#define LIBC_TARGET_CPU_HAS_RINT_DOUBLE
#endif // LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#endif // __VSX__

#endif // LIBC_TARGET_ARCH_IS_ANY_POWERPC && hard-float

// -----------------------------------------------------------------------------
// LoongArch
// -----------------------------------------------------------------------------
#if defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH) && defined(__loongarch_frlen)

#if (__loongarch_frlen >= 32)
#define LIBC_TARGET_CPU_HAS_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_SQRT_FLOAT
#define LIBC_TARGET_CPU_HAS_FMA_FLOAT
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_FLOAT
#if defined(__loongarch_sx)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_FLOAT
#define LIBC_TARGET_CPU_HAS_RINT_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_FLOAT
#endif // __loongarch_sx
#endif // __loongarch_frlen >= 32
#if (__loongarch_frlen >= 64)
#define LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_SQRT_DOUBLE
#define LIBC_TARGET_CPU_HAS_FMA_DOUBLE
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_DOUBLE
#if defined(__loongarch_sx)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_DOUBLE
#define LIBC_TARGET_CPU_HAS_RINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_DOUBLE
#endif // __loongarch_sx
#endif // __loongarch_frlen >= 64

#endif // LIBC_TARGET_ARCH_IS_ANY_LOONGARCH && __loongarch_frlen

// -----------------------------------------------------------------------------
// SystemZ (s390x)
// -----------------------------------------------------------------------------
// Note: Clang does not predefine a soft-float macro under -msoft-float on
// s390x.
#if defined(LIBC_TARGET_ARCH_IS_S390X) && !defined(__SOFT_FLOAT__) &&          \
    !defined(_SOFT_FLOAT)

#define LIBC_TARGET_CPU_HAS_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_FPU_DOUBLE
#define LIBC_TARGET_CPU_HAS_SQRT_FLOAT
#define LIBC_TARGET_CPU_HAS_SQRT_DOUBLE
#define LIBC_TARGET_CPU_HAS_FMA_FLOAT
#define LIBC_TARGET_CPU_HAS_FMA_DOUBLE
#if defined(__ARCH__) && (__ARCH__ >= 9)
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_FLOAT
#define LIBC_TARGET_CPU_HAS_CEIL_FLOOR_TRUNC_DOUBLE
#define LIBC_TARGET_CPU_HAS_RINT_FLOAT
#define LIBC_TARGET_CPU_HAS_RINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_NEARBYINT_FLOAT
#define LIBC_TARGET_CPU_HAS_NEARBYINT_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUNDEVEN_DOUBLE
#define LIBC_TARGET_CPU_HAS_ROUND_FLOAT
#define LIBC_TARGET_CPU_HAS_ROUND_DOUBLE
#endif // s390x z196+
#if defined(__ARCH__) && (__ARCH__ >= 12) && defined(__VX__)
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_FLOAT
#define LIBC_TARGET_CPU_HAS_FMAX_FMIN_DOUBLE
#endif // s390x z14+ && __VX__

#endif // LIBC_TARGET_ARCH_IS_S390X && hard-float

// -----------------------------------------------------------------------------
// Hexagon
// -----------------------------------------------------------------------------
// Hexagon has hardware single-precision FPU and FMA (sfmpy), but no hardware
// sqrt, round, or double-precision FMA.
#if defined(LIBC_TARGET_ARCH_IS_HEXAGON)

#define LIBC_TARGET_CPU_HAS_FPU_FLOAT
#define LIBC_TARGET_CPU_HAS_FMA_FLOAT

#endif // LIBC_TARGET_ARCH_IS_HEXAGON

// Target hardware FPU underflow detection at the minimum normal boundary
// (IEEE 754-2019 Section 7.5): x86, RISC-V, Hexagon, and LoongArch detect
// underflow after rounding; ARM/AArch64, PowerPC, SPARC, s390x, and MIPS
// detect underflow before rounding.
#if defined(LIBC_TARGET_ARCH_IS_X86) ||                                        \
    defined(LIBC_TARGET_ARCH_IS_ANY_RISCV) ||                                  \
    defined(LIBC_TARGET_ARCH_IS_HEXAGON) ||                                    \
    defined(LIBC_TARGET_ARCH_IS_ANY_LOONGARCH)
#define LIBC_TARGET_CPU_HAS_UNDERFLOW_AFTER_ROUNDING
#endif // LIBC_TARGET_CPU_HAS_UNDERFLOW_AFTER_ROUNDING

namespace LIBC_NAMESPACE_DECL {

template <typename T> struct TargetCpuHasFma {
  static constexpr bool VALUE = false;
};

#ifdef LIBC_TARGET_CPU_HAS_FMA_FLOAT
template <> struct TargetCpuHasFma<float> {
  static constexpr bool VALUE = true;
};
#endif // LIBC_TARGET_CPU_HAS_FMA_FLOAT

#ifdef LIBC_TARGET_CPU_HAS_FMA_DOUBLE
template <> struct TargetCpuHasFma<double> {
  static constexpr bool VALUE = true;
};
#endif // LIBC_TARGET_CPU_HAS_FMA_DOUBLE

} // namespace LIBC_NAMESPACE_DECL

#endif // LLVM_LIBC_SRC___SUPPORT_MACROS_PROPERTIES_CPU_FEATURES_H
