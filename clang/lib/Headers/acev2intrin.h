/*===-------------- acev2intrin.h - ACEV2 intrinsics -*- C/C++ -*------------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===------------------------------------------------------------------------===
 */

#ifndef __IMMINTRIN_H
#error "Never use <acev2intrin.h> directly; include <immintrin.h> instead."
#endif /* __IMMINTRIN_H */

#ifndef __ACEV2INTRIN_H
#define __ACEV2INTRIN_H
#if defined(__x86_64__) && defined(__SSE2__)

// The ACE v2 outer products reuse the ACE v1 tile type (__acetile) and the
// scale group selector macros (_MM_ACE_SCALE_A and _MM_ACE_SCALE_B) from
// <acev1intrin.h>.

// clang-format off

/// Select the E5M3 block scale format for the rank-8 MX outer product
/// intrinsics. Both the A and B scales are then read as E5M3 instead of the
/// default E8M0. Combine with \c _MM_ACE_SCALE_A and \c _MM_ACE_SCALE_B
/// using a bitwise OR.
///
/// \headerfile <immintrin.h>
#define _MM_ACE_SCALE_E5M3 (1 << 6)

/// Rank-4 MX INT8 outer product. A = MX INT8 signed, B = MX INT8 unsigned. OCP
/// MX block scaling via the BSR, with FP32 accumulation into the destination
/// tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP4MXBSUPS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512i) of MX INT8 signed values.
/// \param src2
///    The B input: ZMM vector (__m512i) of MX INT8 unsigned values.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B; all other bits are reserved and must be zero.
#define _tile_op4mxbsu_ps(dst, src1, src2, imm)                                \
  __builtin_ia32_top4mxbsups((dst), (__v64qi)(src1), (__v64qi)(src2), (imm))

/// Rank-4 MX INT8 outer product. A = MX INT8 unsigned, B = MX INT8 signed. OCP
/// MX block scaling via the BSR, with FP32 accumulation into the destination
/// tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP4MXBUSPS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512i) of MX INT8 unsigned values.
/// \param src2
///    The B input: ZMM vector (__m512i) of MX INT8 signed values.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B; all other bits are reserved and must be zero.
#define _tile_op4mxbus_ps(dst, src1, src2, imm)                                \
  __builtin_ia32_top4mxbusps((dst), (__v64qi)(src1), (__v64qi)(src2), (imm))

/// Rank-4 MX INT8 outer product. A = MX INT8 unsigned, B = MX INT8 unsigned.
/// OCP MX block scaling via the BSR, with FP32 accumulation into the
/// destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP4MXBUUPS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512i) of MX INT8 unsigned values.
/// \param src2
///    The B input: ZMM vector (__m512i) of MX INT8 unsigned values.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B; all other bits are reserved and must be zero.
#define _tile_op4mxbuu_ps(dst, src1, src2, imm)                                \
  __builtin_ia32_top4mxbuups((dst), (__v64qi)(src1), (__v64qi)(src2), (imm))

/// Rank-8 MX FP4 outer product. A = FP4 E2M1, B = FP4 E2M1. OCP MX block
/// scaling via the BSR, in the format selected by the immediate, with FP32
/// accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXBF4PS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512i) of FP4 E2M1 values, two per byte.
/// \param src2
///    The B input: ZMM vector (__m512i) of FP4 E2M1 values, two per byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define _tile_op8fmxbf4_ps(dst, src1, src2, imm)                               \
  __builtin_ia32_top8fmxbf4ps((dst), (__v64qi)(src1), (__v64qi)(src2), (imm))

/// Rank-8 MX INT4 outer product. A = MX INT4 signed, B = MX INT4 signed. OCP MX
/// block scaling via the BSR, in the format selected by the immediate, with
/// FP32 accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXNSSPS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512i) of MX INT4 signed values, two per byte.
/// \param src2
///    The B input: ZMM vector (__m512i) of MX INT4 signed values, two per byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define _tile_op8fmxnss_ps(dst, src1, src2, imm)                               \
  __builtin_ia32_top8fmxnssps((dst), (__v64qi)(src1), (__v64qi)(src2), (imm))

/// Rank-8 MX INT4 outer product. A = MX INT4 signed, B = MX INT4 unsigned. OCP
/// MX block scaling via the BSR, in the format selected by the immediate, with
/// FP32 accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXNSUPS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512i) of MX INT4 signed values, two per byte.
/// \param src2
///    The B input: ZMM vector (__m512i) of MX INT4 unsigned values, two per
///    byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define _tile_op8fmxnsu_ps(dst, src1, src2, imm)                               \
  __builtin_ia32_top8fmxnsups((dst), (__v64qi)(src1), (__v64qi)(src2), (imm))

/// Rank-8 MX INT4 outer product. A = MX INT4 unsigned, B = MX INT4 signed. OCP
/// MX block scaling via the BSR, in the format selected by the immediate, with
/// FP32 accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXNUSPS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512i) of MX INT4 unsigned values, two per
///    byte.
/// \param src2
///    The B input: ZMM vector (__m512i) of MX INT4 signed values, two per byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define _tile_op8fmxnus_ps(dst, src1, src2, imm)                               \
  __builtin_ia32_top8fmxnusps((dst), (__v64qi)(src1), (__v64qi)(src2), (imm))

/// Rank-8 MX INT4 outer product. A = MX INT4 unsigned, B = MX INT4 unsigned.
/// OCP MX block scaling via the BSR, in the format selected by the immediate,
/// with FP32 accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXNUUPS </c> instruction.
///
/// \param dst
///    Destination/accumulator tile register ID (0-7).
/// \param src1
///    The A input: ZMM vector (__m512i) of MX INT4 unsigned values, two per
///    byte.
/// \param src2
///    The B input: ZMM vector (__m512i) of MX INT4 unsigned values, two per
///    byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define _tile_op8fmxnuu_ps(dst, src1, src2, imm)                               \
  __builtin_ia32_top8fmxnuups((dst), (__v64qi)(src1), (__v64qi)(src2), (imm))

/// Rank-4 MX INT8 outer product. A = MX INT8 signed, B = MX INT8 unsigned. OCP
/// MX block scaling via the BSR, with FP32 accumulation into the destination
/// tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP4MXBSUPS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector of MX INT8 signed values.
/// \param src2
///    The B input: ZMM vector of MX INT8 unsigned values.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B; all other bits are reserved and must be zero.
#define __tile_ace_top4mxbsups(dst, src1, src2, imm)                           \
  (*(dst) = __builtin_ia32_top4mxbsups_internal(                               \
       16, 64, (imm), *(dst), (__v64qi)(src1), (__v64qi)(src2)))

/// Rank-4 MX INT8 outer product. A = MX INT8 unsigned, B = MX INT8 signed. OCP
/// MX block scaling via the BSR, with FP32 accumulation into the destination
/// tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP4MXBUSPS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector of MX INT8 unsigned values.
/// \param src2
///    The B input: ZMM vector of MX INT8 signed values.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B; all other bits are reserved and must be zero.
#define __tile_ace_top4mxbusps(dst, src1, src2, imm)                           \
  (*(dst) = __builtin_ia32_top4mxbusps_internal(                               \
       16, 64, (imm), *(dst), (__v64qi)(src1), (__v64qi)(src2)))

/// Rank-4 MX INT8 outer product. A = MX INT8 unsigned, B = MX INT8 unsigned.
/// OCP MX block scaling via the BSR, with FP32 accumulation into the
/// destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP4MXBUUPS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector of MX INT8 unsigned values.
/// \param src2
///    The B input: ZMM vector of MX INT8 unsigned values.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B; all other bits are reserved and must be zero.
#define __tile_ace_top4mxbuups(dst, src1, src2, imm)                           \
  (*(dst) = __builtin_ia32_top4mxbuups_internal(                               \
       16, 64, (imm), *(dst), (__v64qi)(src1), (__v64qi)(src2)))

/// Rank-8 MX FP4 outer product. A = FP4 E2M1, B = FP4 E2M1. OCP MX block
/// scaling via the BSR, in the format selected by the immediate, with FP32
/// accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXBF4PS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector of FP4 E2M1 values, two per byte.
/// \param src2
///    The B input: ZMM vector of FP4 E2M1 values, two per byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define __tile_ace_top8fmxbf4ps(dst, src1, src2, imm)                          \
  (*(dst) = __builtin_ia32_top8fmxbf4ps_internal(                              \
       16, 64, (imm), *(dst), (__v64qi)(src1), (__v64qi)(src2)))

/// Rank-8 MX INT4 outer product. A = MX INT4 signed, B = MX INT4 signed. OCP MX
/// block scaling via the BSR, in the format selected by the immediate, with
/// FP32 accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXNSSPS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector of MX INT4 signed values, two per byte.
/// \param src2
///    The B input: ZMM vector of MX INT4 signed values, two per byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define __tile_ace_top8fmxnssps(dst, src1, src2, imm)                          \
  (*(dst) = __builtin_ia32_top8fmxnssps_internal(                              \
       16, 64, (imm), *(dst), (__v64qi)(src1), (__v64qi)(src2)))

/// Rank-8 MX INT4 outer product. A = MX INT4 signed, B = MX INT4 unsigned. OCP
/// MX block scaling via the BSR, in the format selected by the immediate, with
/// FP32 accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXNSUPS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector of MX INT4 signed values, two per byte.
/// \param src2
///    The B input: ZMM vector of MX INT4 unsigned values, two per
///    byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define __tile_ace_top8fmxnsups(dst, src1, src2, imm)                          \
  (*(dst) = __builtin_ia32_top8fmxnsups_internal(                              \
       16, 64, (imm), *(dst), (__v64qi)(src1), (__v64qi)(src2)))

/// Rank-8 MX INT4 outer product. A = MX INT4 unsigned, B = MX INT4 signed. OCP
/// MX block scaling via the BSR, in the format selected by the immediate, with
/// FP32 accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXNUSPS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector of MX INT4 unsigned values, two per
///    byte.
/// \param src2
///    The B input: ZMM vector of MX INT4 signed values, two per byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define __tile_ace_top8fmxnusps(dst, src1, src2, imm)                          \
  (*(dst) = __builtin_ia32_top8fmxnusps_internal(                              \
       16, 64, (imm), *(dst), (__v64qi)(src1), (__v64qi)(src2)))

/// Rank-8 MX INT4 outer product. A = MX INT4 unsigned, B = MX INT4 unsigned.
/// OCP MX block scaling via the BSR, in the format selected by the immediate,
/// with FP32 accumulation into the destination tile.
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the <c> TOP8FMXNUUPS </c> instruction.
///
/// \param dst
///    Pointer to destination/accumulator __acetile.
/// \param src1
///    The A input: ZMM vector of MX INT4 unsigned values, two per
///    byte.
/// \param src2
///    The B input: ZMM vector of MX INT4 unsigned values, two per
///    byte.
/// \param imm
///    Scale group selector, formed from \c _MM_ACE_SCALE_A and
///    \c _MM_ACE_SCALE_B, optionally ORed with \c _MM_ACE_SCALE_E5M3; all other
///    bits are reserved and must be zero.
#define __tile_ace_top8fmxnuups(dst, src1, src2, imm)                          \
  (*(dst) = __builtin_ia32_top8fmxnuups_internal(                              \
       16, 64, (imm), *(dst), (__v64qi)(src1), (__v64qi)(src2)))

// clang-format on

#endif /* __x86_64__ && __SSE2__ */
#endif /* __ACEV2INTRIN_H */
