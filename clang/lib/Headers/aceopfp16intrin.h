/*===--------- aceopfp16intrin.h - ACE_OP_FP16 intrinsics -*- C/C++ -*------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===------------------------------------------------------------------------===
 */

#ifndef __IMMINTRIN_H
#error "Never use <aceopfp16intrin.h> directly; include <immintrin.h> instead."
#endif /* __IMMINTRIN_H */

#ifndef __ACEOPFP16INTRIN_H
#define __ACEOPFP16INTRIN_H
#if defined(__x86_64__) && defined(__SSE2__)

/* Define the default attributes for the functions in this file. */
#define __DEFAULT_FN_ATTRS_ACE_OP_FP16                                         \
  __attribute__((__always_inline__, __nodebug__, __target__("aceopfp16")))

// clang-format off

/// Compute 2-way outer product of FP16 pairs, accumulating to FP32.
/// Each FP16 pair from src1 and src2 produces two FP32 products that
/// are accumulated into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP2PHPS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    First source ZMM vector (__m512h) containing 32 FP16 values.
/// \param src2
///    Second source ZMM vector (__m512h) containing 32 FP16 values.
#define _tile_op2ph_ps(dst, src1, src2)                                        \
  __builtin_ia32_top2phps((dst), (__v32hf)(src1), (__v32hf)(src2))

/// Compute 2-way outer product of FP16 to FP32.
/// Multiplies 32 FP16 values from each source, producing a 16x16 grid
/// of FP32 sums accumulated into the ACE tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP2PHPS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    First source ZMM vector (__m512h) containing 32 FP16 values.
/// \param src2
///    Second source ZMM vector (__m512h) containing 32 FP16 values.
__DEFAULT_FN_ATTRS_ACE_OP_FP16
static __inline__ void __tile_ace_top2phps(__acetile *dst, __m512h src1,
                                           __m512h src2) {
  *dst = __builtin_ia32_top2phps_internal(16, 64, *dst, (__v32hf)src1,
                                          (__v32hf)src2);
}

// clang-format on

#undef __DEFAULT_FN_ATTRS_ACE_OP_FP16

#endif /* __x86_64__ && __SSE2__ */
#endif /* __ACEOPFP16INTRIN_H */
