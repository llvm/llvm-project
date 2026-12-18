/*===--------- aceopfp32intrin.h - ACE_OP_FP32 intrinsics -*- C/C++ -*------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===------------------------------------------------------------------------===
 */

#ifndef __IMMINTRIN_H
#error "Never use <aceopfp32intrin.h> directly; include <immintrin.h> instead."
#endif /* __IMMINTRIN_H */

#ifndef __ACEOPFP32INTRIN_H
#define __ACEOPFP32INTRIN_H
#if defined(__x86_64__) && defined(__SSE2__)

/* Define the default attributes for the functions in this file. */
#define __DEFAULT_FN_ATTRS_ACE_OP_FP32                                         \
  __attribute__((__always_inline__, __nodebug__, __target__("aceopfp32")))

// clang-format off

/// Rank-1 FP32 outer product with FP32 accumulation into the destination tile,
/// using the current MXCSR rounding mode.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP1PS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512) of 16 FP32 values.
/// \param src2
///    The B input: ZMM vector (__m512) of 16 FP32 values.
#define _tile_op1ps(dst, src1, src2)                                           \
  __builtin_ia32_top1ps_round((dst), (__v16sf)(src1), (__v16sf)(src2),         \
                              _MM_FROUND_CUR_DIRECTION)

/// Rank-1 FP32 outer product with FP32 accumulation into the destination tile,
/// with explicit rounding mode and exception suppression.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP1PS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512) of 16 FP32 values.
/// \param src2
///    The B input: ZMM vector (__m512) of 16 FP32 values.
/// \param r
///    Rounding control combined with \c _MM_FROUND_NO_EXC, or
///    \c _MM_FROUND_CUR_DIRECTION.
#define _tile_op1_round_ps(dst, src1, src2, r)                                 \
  __builtin_ia32_top1ps_round((dst), (__v16sf)(src1), (__v16sf)(src2), (int)(r))

/// Rank-1 FP32 outer product with FP32 accumulation into the destination
/// __acetile, using the current MXCSR rounding mode.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP1PS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector (__m512) of 16 FP32 values.
/// \param src2
///    The B input: ZMM vector (__m512) of 16 FP32 values.
__DEFAULT_FN_ATTRS_ACE_OP_FP32
static __inline__ void __tile_ace_top1ps(__acetile *dst, __m512 src1,
                                         __m512 src2) {
  *dst = __builtin_ia32_top1ps_internal(16, 64, *dst, (__v16sf)src1,
                                        (__v16sf)src2,
                                        _MM_FROUND_CUR_DIRECTION);
}

/// Rank-1 FP32 outer product with FP32 accumulation into the destination
/// __acetile, with explicit rounding mode and exception suppression.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP1PS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector (__m512) of 16 FP32 values.
/// \param src2
///    The B input: ZMM vector (__m512) of 16 FP32 values.
/// \param r
///    Rounding control combined with \c _MM_FROUND_NO_EXC, or
///    \c _MM_FROUND_CUR_DIRECTION.
#define __tile_ace_top1ps_round(dst, src1, src2, r)                            \
  __extension__({                                                              \
    __acetile *__tile_ace_dst = (dst);                                         \
    (void)(*__tile_ace_dst = __builtin_ia32_top1ps_internal(                   \
               16, 64, *__tile_ace_dst, (__v16sf)(src1), (__v16sf)(src2),      \
               (int)(r)));                                                     \
  })

// clang-format on

#undef __DEFAULT_FN_ATTRS_ACE_OP_FP32

#endif /* __x86_64__ && __SSE2__ */
#endif /* __ACEOPFP32INTRIN_H */
