/*===--------- avx10v1aux_512intrin.h - AVX10V1AUX 512 -------------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===-----------------------------------------------------------------------===
 */
#ifndef __IMMINTRIN_H
#error                                                                         \
    "Never use <avx10v1aux_512intrin.h> directly; include <immintrin.h> instead."
#endif // __IMMINTRIN_H

#ifdef __SSE2__

#ifndef __AVX10V1AUX_512INTRIN_H
#define __AVX10V1AUX_512INTRIN_H

/* Define the default attributes for the functions in this file. */
#define __DEFAULT_FN_ATTRS512                                                  \
  __attribute__((__always_inline__, __nodebug__, __target__("avx10v1aux"),     \
                 __min_vector_width__(512)))

// clang-format off

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed
///    single-precision (32-bit) floating-point elements to a 512-bit vector
///    containing FP16 elements.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF i < 16
///     dst.fp16[i] := convert_fp32_to_fp16(__B.fp32[i])
///   ELSE
///     dst.fp16[i] := convert_fp32_to_fp16(__A.fp32[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param __A
///    A 512-bit vector of [16 x float].
/// \param __B
///    A 512-bit vector of [16 x float].
/// \returns
///    A 512-bit vector of [32 x fp16]. Lower elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m512h __DEFAULT_FN_ATTRS512 _mm512_cvtx2ps_ph(__m512 __A,
                                                                  __m512 __B) {
  return (__m512h)__builtin_ia32_vcvt2ps2phx512_mask(
      (__v16sf)__A, (__v16sf)__B, (__v32hf)_mm512_setzero_ph(), (__mmask32)(-1),
      _MM_FROUND_CUR_DIRECTION);
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed
///    single-precision (32-bit) floating-point elements to a 512-bit vector
///    containing FP16 elements. Merging mask \a __U is used to determine if
///    given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     IF i < 16
///       dst.fp16[i] := convert_fp32_to_fp16(__B.fp32[i])
///     ELSE
///       dst.fp16[i] := convert_fp32_to_fp16(__A.fp32[i - 16])
///     FI
///   ELSE
///     dst.fp16[i] := __W.fp16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param __W
///    A 512-bit vector of [32 x fp16].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [16 x float].
/// \param __B
///    A 512-bit vector of [16 x float].
/// \returns
///    A 512-bit vector of [32 x fp16]. Lower elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512h __DEFAULT_FN_ATTRS512
_mm512_mask_cvtx2ps_ph(__m512h __W, __mmask32 __U, __m512 __A, __m512 __B) {
  return (__m512h)__builtin_ia32_vcvt2ps2phx512_mask(
      (__v16sf)__A, (__v16sf)__B, (__v32hf)__W, (__mmask32)__U,
      _MM_FROUND_CUR_DIRECTION);
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed
///    single-precision (32-bit) floating-point elements to a 512-bit vector
///    containing FP16 elements. Zeroing mask \a __U is used to determine if
///    given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     IF i < 16
///       dst.fp16[i] := convert_fp32_to_fp16(__B.fp32[i])
///     ELSE
///       dst.fp16[i] := convert_fp32_to_fp16(__A.fp32[i - 16])
///     FI
///   ELSE
///     dst.fp16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [16 x float].
/// \param __B
///    A 512-bit vector of [16 x float].
/// \returns
///    A 512-bit vector of [32 x fp16]. Lower elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then zero is taken instead.
static __inline__ __m512h __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtx2ps_ph(__mmask32 __U, __m512 __A, __m512 __B) {
  return (__m512h)__builtin_ia32_vcvt2ps2phx512_mask(
      (__v16sf)__A, (__v16sf)__B, (__v32hf)_mm512_setzero_ph(), (__mmask32)__U,
      _MM_FROUND_CUR_DIRECTION);
}

/// Convert two 512-bit vectors, \a A and \a B, containing packed
///    single-precision (32-bit) floating-point elements to a 512-bit vector
///    containing FP16 elements. Rounding is done according to the rounding
///    parameter \a R.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF i < 16
///     dst.fp16[i] := convert_fp32_to_fp16(B.fp32[i])
///   ELSE
///     dst.fp16[i] := convert_fp32_to_fp16(A.fp32[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param A
///    A 512-bit vector of [16 x float].
/// \param B
///    A 512-bit vector of [16 x float].
/// \param R
///    Rounding mode. One of the following values: \n
///    (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC) \n
///    (_MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC) \n
///    (_MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC) \n
///    (_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC) \n
///    _MM_FROUND_CUR_DIRECTION
/// \returns
///    A 512-bit vector of [32 x fp16]. Lower elements correspond to the
///    (converted) elements from \a B; higher order elements correspond to the
///    (converted) elements from \a A.
#define _mm512_cvtx_round2ps_ph(A, B, R)                                       \
  ((__m512h)__builtin_ia32_vcvt2ps2phx512_mask(                                \
      (__v16sf)(A), (__v16sf)(B), (__v32hf)_mm512_undefined_ph(),              \
      (__mmask32)(-1), (const int)(R)))

/// Convert two 512-bit vectors, \a A and \a B, containing packed
///    single-precision (32-bit) floating-point elements to a 512-bit vector
///    containing FP16 elements. Rounding is done according to the rounding
///    parameter \a R. Merging mask \a U is used to determine if given element
///    should be taken from \a W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF U[i]
///     IF i < 16
///       dst.fp16[i] := convert_fp32_to_fp16(B.fp32[i])
///     ELSE
///       dst.fp16[i] := convert_fp32_to_fp16(A.fp32[i - 16])
///     FI
///   ELSE
///     dst.fp16[i] := W.fp16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param W
///    A 512-bit vector of [32 x fp16].
/// \param U
///    A 32-bit merging mask.
/// \param A
///    A 512-bit vector of [16 x float].
/// \param B
///    A 512-bit vector of [16 x float].
/// \param R
///    Rounding mode. One of the following values: \n
///    (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC) \n
///    (_MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC) \n
///    (_MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC) \n
///    (_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC) \n
///    _MM_FROUND_CUR_DIRECTION
/// \returns
///    A 512-bit vector of [32 x fp16]. Lower elements correspond to the
///    (converted) elements from \a B; higher order elements correspond to the
///    (converted) elements from \a A. If corresponding mask bit is not set,
///    then element from \a W is taken instead.
#define _mm512_mask_cvtx_round2ps_ph(W, U, A, B, R)                            \
  ((__m512h)__builtin_ia32_vcvt2ps2phx512_mask((__v16sf)(A), (__v16sf)(B),     \
                                               (__v32hf)(W), (__mmask32)(U),   \
                                               (const int)(R)))

/// Convert two 512-bit vectors, \a A and \a B, containing packed
///    single-precision (32-bit) floating-point elements to a 512-bit vector
///    containing FP16 elements. Rounding is done according to the rounding
///    parameter \a R. Zeroing mask \a U is used to determine if given element
///    should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF U[i]
///     IF i < 16
///       dst.fp16[i] := convert_fp32_to_fp16(B.fp32[i])
///     ELSE
///       dst.fp16[i] := convert_fp32_to_fp16(A.fp32[i - 16])
///     FI
///   ELSE
///     dst.fp16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param U
///    A 32-bit zeroing mask.
/// \param A
///    A 512-bit vector of [16 x float].
/// \param B
///    A 512-bit vector of [16 x float].
/// \param R
///    Rounding mode. One of the following values: \n
///    (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC) \n
///    (_MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC) \n
///    (_MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC) \n
///    (_MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC) \n
///    _MM_FROUND_CUR_DIRECTION
/// \returns
///    A 512-bit vector of [32 x fp16]. Lower elements correspond to the
///    (converted) elements from \a B; higher order elements correspond to the
///    (converted) elements from \a A. If corresponding mask bit is not set,
///    then zero is taken instead.
#define _mm512_maskz_cvtx_round2ps_ph(U, A, B, R)                              \
  ((__m512h)__builtin_ia32_vcvt2ps2phx512_mask(                                \
      (__v16sf)(A), (__v16sf)(B), (__v32hf)_mm512_setzero_ph(),                \
      (__mmask32)(U), (const int)(R)))

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   dst.bf8[i] := convert_fp16_to_bf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Elements correspond to the converted
///    elements from \a __B using biases from \a __A.
static __inline__ __m256i
    __DEFAULT_FN_ATTRS512 _mm512_cvtbiasph_bf8(__m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2bf8_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)_mm256_undefined_si256(),
      (__mmask32)-1);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Merging mask \a __U is used to
///    determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.bf8[i] :=
///         convert_fp16_to_bf8_with_bias(__A.int8[2 * i], __B.fp16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512 _mm512_mask_cvtbiasph_bf8(
    __m256i __W, __mmask32 __U, __m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2bf8_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)(__m256i)__W, (__mmask32)__U);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.bf8[i] :=
///         convert_fp16_to_bf8_with_bias(__A.int8[2 * i], __B.fp16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtbiasph_bf8(__mmask32 __U, __m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2bf8_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)(__m256i)_mm256_setzero_si256(),
      (__mmask32)__U);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   dst.bf8[i] :=
///       convert_fp16_to_bf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Elements correspond to the converted
///    elements from \a __B using biases from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_biasph_bf8(__m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2bf8s_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)_mm256_undefined_si256(),
      (__mmask32)-1);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Results are saturated. Merging mask
///    \a __U is used to determine if given element should be taken from \a __W
///    instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.bf8[i] :=
///         convert_fp16_to_bf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512 _mm512_mask_cvts_biasph_bf8(
    __m256i __W, __mmask32 __U, __m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2bf8s_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)(__m256i)__W, (__mmask32)__U);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Results are saturated. Zeroing mask
///    \a __U is used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.bf8[i] :=
///         convert_fp16_to_bf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_biasph_bf8(__mmask32 __U, __m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2bf8s_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)(__m256i)_mm256_setzero_si256(),
      (__mmask32)__U);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   dst.hf8[i] := convert_fp16_to_hf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Elements correspond to the converted
///    elements from \a __B using biases from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvtbiasph_hf8(__m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2hf8_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)_mm256_undefined_si256(),
      (__mmask32)-1);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Merging mask \a __U is used to
///    determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.hf8[i] :=
///         convert_fp16_to_hf8_with_bias(__A.int8[2 * i], __B.fp16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512 _mm512_mask_cvtbiasph_hf8(
    __m256i __W, __mmask32 __U, __m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2hf8_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)(__m256i)__W, (__mmask32)__U);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.hf8[i] :=
///         convert_fp16_to_hf8_with_bias(__A.int8[2 * i], __B.fp16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtbiasph_hf8(__mmask32 __U, __m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2hf8_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)(__m256i)_mm256_setzero_si256(),
      (__mmask32)__U);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   dst.hf8[i] :=
///       convert_fp16_to_hf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Elements correspond to the converted
///    elements from \a __B using biases from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_biasph_hf8(__m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2hf8s_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)_mm256_undefined_si256(),
      (__mmask32)-1);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Results are saturated. Merging mask
///    \a __U is used to determine if given element should be taken from \a __W
///    instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.hf8[i] :=
///         convert_fp16_to_hf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512 _mm512_mask_cvts_biasph_hf8(
    __m256i __W, __mmask32 __U, __m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2hf8s_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)(__m256i)__W, (__mmask32)__U);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of
///    each 16-bit integer stored in \a __A. Results are saturated. Zeroing mask
///    \a __U is used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.hf8[i] :=
///         convert_fp16_to_hf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_biasph_hf8(__mmask32 __U, __m512i __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvtbiasph2hf8s_512_mask(
      (__v64qi)__A, (__v32hf)__B, (__v32qi)(__m256i)_mm256_setzero_si256(),
      (__mmask32)__U);
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF i < 32
///     dst.bf8[i] := convert_fp16_to_bf8(__B.fp16[i])
///   ELSE
///     dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x bf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_cvt2ph_bf8(__m512h __A,
                                                                  __m512h __B) {
  return (__m512i)__builtin_ia32_vcvt2ph2bf8_512((__v32hf)(__A),
                                                 (__v32hf)(__B));
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF __U[i]
///     IF i < 32
///       dst.bf8[i] := convert_fp16_to_bf8(__B.fp16[i])
///     ELSE
///       dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i - 32])
///     FI
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8 instruction.
///
/// \param __W
///    A 512-bit vector of [64 x bf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x bf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvt2ph_bf8(__m512i __W, __mmask64 __U, __m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      (__mmask64)__U, (__v64qi)_mm512_cvt2ph_bf8(__A, __B), (__v64qi)__W);
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF __U[i]
///     IF i < 32
///       dst.bf8[i] := convert_fp16_to_bf8(__B.fp16[i])
///     ELSE
///       dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i - 32])
///     FI
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8 instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x bf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    zero is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvt2ph_bf8(__mmask64 __U, __m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      (__mmask64)__U, (__v64qi)_mm512_cvt2ph_bf8(__A, __B),
      (__v64qi)(__m512i)_mm512_setzero_si512());
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements.
///    Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF i < 32
///     dst.bf8[i] := convert_fp16_to_bf8_saturate(__B.fp16[i])
///   ELSE
///     dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x bf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_cvts_2ph_bf8(__m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_vcvt2ph2bf8s_512((__v32hf)(__A),
                                                  (__v32hf)(__B));
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead. Resulting elements are saturated in case of
///    overflow.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF __U[i]
///     IF i < 32
///       dst.bf8[i] := convert_fp16_to_bf8_saturate(__B.fp16[i])
///     ELSE
///       dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i - 32])
///     FI
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8S instruction.
///
/// \param __W
///    A 512-bit vector of [64 x bf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x bf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_2ph_bf8(__m512i __W, __mmask64 __U, __m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      (__mmask64)__U, (__v64qi)_mm512_cvts_2ph_bf8(__A, __B), (__v64qi)__W);
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF __U[i]
///     IF i < 32
///       dst.bf8[i] := convert_fp16_to_bf8_saturate(__B.fp16[i])
///     ELSE
///       dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i - 32])
///     FI
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8S instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x bf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    zero is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_2ph_bf8(__mmask64 __U, __m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      (__mmask64)__U, (__v64qi)_mm512_cvts_2ph_bf8(__A, __B),
      (__v64qi)(__m512i)_mm512_setzero_si512());
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF i < 32
///     dst.hf8[i] := convert_fp16_to_hf8(__B.fp16[i])
///   ELSE
///     dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x hf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_cvt2ph_hf8(__m512h __A,
                                                                  __m512h __B) {
  return (__m512i)__builtin_ia32_vcvt2ph2hf8_512((__v32hf)(__A),
                                                 (__v32hf)(__B));
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF __U[i]
///     IF i < 32
///       dst.hf8[i] := convert_fp16_to_hf8(__B.fp16[i])
///     ELSE
///       dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i - 32])
///     FI
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8 instruction.
///
/// \param __W
///    A 512-bit vector of [64 x hf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x hf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvt2ph_hf8(__m512i __W, __mmask64 __U, __m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      (__mmask64)__U, (__v64qi)_mm512_cvt2ph_hf8(__A, __B), (__v64qi)__W);
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF __U[i]
///     IF i < 32
///       dst.hf8[i] := convert_fp16_to_hf8(__B.fp16[i])
///     ELSE
///       dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i - 32])
///     FI
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8 instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x hf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    zero is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvt2ph_hf8(__mmask64 __U, __m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      (__mmask64)__U, (__v64qi)_mm512_cvt2ph_hf8(__A, __B),
      (__v64qi)(__m512i)_mm512_setzero_si512());
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements.
///    Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF i < 32
///     dst.hf8[i] := convert_fp16_to_hf8_saturate(__B.fp16[i])
///   ELSE
///     dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x hf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_cvts_2ph_hf8(__m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_vcvt2ph2hf8s_512((__v32hf)(__A),
                                                  (__v32hf)(__B));
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead. Resulting elements are saturated in case of
///    overflow.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF __U[i]
///     IF i < 32
///       dst.hf8[i] := convert_fp16_to_hf8_saturate(__B.fp16[i])
///     ELSE
///       dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i - 32])
///     FI
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8S instruction.
///
/// \param __W
///    A 512-bit vector of [64 x hf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x hf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_2ph_hf8(__m512i __W, __mmask64 __U, __m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      (__mmask64)__U, (__v64qi)_mm512_cvts_2ph_hf8(__A, __B), (__v64qi)__W);
}

/// Convert two 512-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 63
///   IF __U[i]
///     IF i < 32
///       dst.hf8[i] := convert_fp16_to_hf8_saturate(__B.fp16[i])
///     ELSE
///       dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i - 32])
///     FI
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8S instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 512-bit vector of [64 x hf8]. Lower 32 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    zero is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_2ph_hf8(__mmask64 __U, __m512h __A, __m512h __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      (__mmask64)__U, (__v64qi)_mm512_cvts_2ph_hf8(__A, __B),
      (__v64qi)(__m512i)_mm512_setzero_si512());
}

/// Convert 256-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 512-bit vector containing FP16 elements. The conversion is
///    exact.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   dst.fp16[i] := convert_hf8_to_fp16(__A.hf8[i])
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82PH instruction.
///
/// \param __A
///    A 256-bit vector of [32 x hf8].
/// \returns
///    A 512-bit vector of [32 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m512h __DEFAULT_FN_ATTRS512 _mm512_cvthf8_ph(__m256i __A) {
  return (__m512h)__builtin_ia32_vcvthf8_2ph512_mask(
      (__v32qi)__A, (__v32hf)(__m512h)_mm512_undefined_ph(), (__mmask32)-1);
}

/// Convert 256-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 512-bit vector containing FP16 elements. The conversion is
///    exact. Merging mask \a __U is used to determine if given element should
///    be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.fp16[i] := convert_hf8_to_fp16(__A.hf8[i])
///   ELSE
///     dst.fp16[i] := __W.fp16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82PH instruction.
///
/// \param __W
///    A 512-bit vector of [32 x fp16].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x hf8].
/// \returns
///    A 512-bit vector of [32 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512h __DEFAULT_FN_ATTRS512
_mm512_mask_cvthf8_ph(__m512h __W, __mmask32 __U, __m256i __A) {
  return (__m512h)__builtin_ia32_vcvthf8_2ph512_mask(
      (__v32qi)__A, (__v32hf)(__m512h)__W, (__mmask32)__U);
}

/// Convert 256-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 512-bit vector containing FP16 elements. The conversion is
///    exact. Zeroing mask \a __U is used to determine if given element should
///    be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.fp16[i] := convert_hf8_to_fp16(__A.hf8[i])
///   ELSE
///     dst.fp16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82PH instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [32 x hf8].
/// \returns
///    A 512-bit vector of [32 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then zero is taken instead.
static __inline__ __m512h __DEFAULT_FN_ATTRS512
_mm512_maskz_cvthf8_ph(__mmask32 __U, __m256i __A) {
  return (__m512h)__builtin_ia32_vcvthf8_2ph512_mask(
      (__v32qi)__A, (__v32hf)(__m512h)_mm512_setzero_ph(), (__mmask32)__U);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512 _mm512_cvtph_bf8(__m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2bf8_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)_mm256_undefined_si256(), (__mmask32)-1);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements. Merging mask \a __U is
///    used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvtph_bf8(__m256i __W, __mmask32 __U, __m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2bf8_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)__W, (__mmask32)__U);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements. Zeroing mask \a __U is
///    used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtph_bf8(__mmask32 __U, __m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2bf8_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)_mm256_setzero_si256(), (__mmask32)__U);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_ph_bf8(__m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2bf8s_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)_mm256_undefined_si256(), (__mmask32)-1);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements. Results are saturated.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_ph_bf8(__m256i __W, __mmask32 __U, __m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2bf8s_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)__W, (__mmask32)__U);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements. Results are saturated.
///    Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_ph_bf8(__mmask32 __U, __m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2bf8s_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)_mm256_setzero_si256(), (__mmask32)__U);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512 _mm512_cvtph_hf8(__m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2hf8_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)_mm256_undefined_si256(), (__mmask32)-1);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements. Merging mask \a __U is
///    used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvtph_hf8(__m256i __W, __mmask32 __U, __m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2hf8_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)__W, (__mmask32)__U);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements. Zeroing mask \a __U is
///    used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtph_hf8(__mmask32 __U, __m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2hf8_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)_mm256_setzero_si256(), (__mmask32)__U);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_ph_hf8(__m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2hf8s_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)_mm256_undefined_si256(), (__mmask32)-1);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements. Results are saturated.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_ph_hf8(__m256i __W, __mmask32 __U, __m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2hf8s_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)__W, (__mmask32)__U);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements. Results are saturated.
///    Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
///   IF __U[i]
///     dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_ph_hf8(__mmask32 __U, __m512h __A) {
  return (__m256i)__builtin_ia32_vcvtph2hf8s_512_mask(
      (__v32hf)__A, (__v32qi)(__m256i)_mm256_setzero_si256(), (__mmask32)__U);
}

// clang-format on

/* VNNI INT8 */
/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.word := SignExtend16(__A.byte[4*j]) *
///                  SignExtend16(__B.byte[4*j])
///     tmp2.word := SignExtend16(__A.byte[4*j+1]) *
///                  SignExtend16(__B.byte[4*j+1])
///     tmp3.word := SignExtend16(__A.byte[4*j+2]) *
///                  SignExtend16(__B.byte[4*j+2])
///     tmp4.word := SignExtend16(__A.byte[4*j+3]) *
///                  SignExtend16(__B.byte[4*j+3])
///     dst.dword[j] := __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSD instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x char].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpbssd_epi32(__m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpdpbssd512((__v16si)__W, (__v64qi)__A,
                                             (__v64qi)__B);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Merging
///    mask \a __U is used to determine if given element should be taken from
///    \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := SignExtend16(__A.byte[4*j]) *
///                      SignExtend16(__B.byte[4*j])
///         tmp2.word := SignExtend16(__A.byte[4*j+1]) *
///                      SignExtend16(__B.byte[4*j+1])
///         tmp3.word := SignExtend16(__A.byte[4*j+2]) *
///                      SignExtend16(__B.byte[4*j+2])
///         tmp4.word := SignExtend16(__A.byte[4*j+3]) *
///                      SignExtend16(__B.byte[4*j+3])
///         dst.dword[j] := __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4
///     ELSE
///         dst.dword[j] := __W.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSD instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_dpbssd_epi32(__m512i __W, __mmask16 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbssd_epi32(__W, __A, __B), (__v16si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Zeroing
///    mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := SignExtend16(__A.byte[4*j]) *
///                      SignExtend16(__B.byte[4*j])
///         tmp2.word := SignExtend16(__A.byte[4*j+1]) *
///                      SignExtend16(__B.byte[4*j+1])
///         tmp3.word := SignExtend16(__A.byte[4*j+2]) *
///                      SignExtend16(__B.byte[4*j+2])
///         tmp4.word := SignExtend16(__A.byte[4*j+3]) *
///                      SignExtend16(__B.byte[4*j+3])
///         dst.dword[j] := __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSD instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpbssd_epi32(
    __mmask16 __U, __m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbssd_epi32(__W, __A, __B),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.word := SignExtend16(__A.byte[4*j]) *
///                  SignExtend16(__B.byte[4*j])
///     tmp2.word := SignExtend16(__A.byte[4*j+1]) *
///                  SignExtend16(__B.byte[4*j+1])
///     tmp3.word := SignExtend16(__A.byte[4*j+2]) *
///                  SignExtend16(__B.byte[4*j+2])
///     tmp4.word := SignExtend16(__A.byte[4*j+3]) *
///                  SignExtend16(__B.byte[4*j+3])
///     dst.dword[j] := SIGNED_DWORD_SATURATE(
///         __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4)
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSDS instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x char].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpbssds_epi32(__m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpdpbssds512((__v16si)__W, (__v64qi)__A,
                                              (__v64qi)__B);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := SignExtend16(__A.byte[4*j]) *
///                      SignExtend16(__B.byte[4*j])
///         tmp2.word := SignExtend16(__A.byte[4*j+1]) *
///                      SignExtend16(__B.byte[4*j+1])
///         tmp3.word := SignExtend16(__A.byte[4*j+2]) *
///                      SignExtend16(__B.byte[4*j+2])
///         tmp4.word := SignExtend16(__A.byte[4*j+3]) *
///                      SignExtend16(__B.byte[4*j+3])
///         dst.dword[j] := SIGNED_DWORD_SATURATE(
///             __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4)
///     ELSE
///         dst.dword[j] := __W.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSDS instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_mask_dpbssds_epi32(
    __m512i __W, __mmask16 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbssds_epi32(__W, __A, __B), (__v16si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := SignExtend16(__A.byte[4*j]) *
///                      SignExtend16(__B.byte[4*j])
///         tmp2.word := SignExtend16(__A.byte[4*j+1]) *
///                      SignExtend16(__B.byte[4*j+1])
///         tmp3.word := SignExtend16(__A.byte[4*j+2]) *
///                      SignExtend16(__B.byte[4*j+2])
///         tmp4.word := SignExtend16(__A.byte[4*j+3]) *
///                      SignExtend16(__B.byte[4*j+3])
///         dst.dword[j] := SIGNED_DWORD_SATURATE(
///             __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4)
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSDS instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpbssds_epi32(
    __mmask16 __U, __m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbssds_epi32(__W, __A, __B),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.word := Signed(SignExtend16(__A.byte[4*j]) *
///                         ZeroExtend16(__B.byte[4*j]))
///     tmp2.word := Signed(SignExtend16(__A.byte[4*j+1]) *
///                         ZeroExtend16(__B.byte[4*j+1]))
///     tmp3.word := Signed(SignExtend16(__A.byte[4*j+2]) *
///                         ZeroExtend16(__B.byte[4*j+2]))
///     tmp4.word := Signed(SignExtend16(__A.byte[4*j+3]) *
///                         ZeroExtend16(__B.byte[4*j+3]))
///     dst.dword[j] := __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUD instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpbsud_epi32(__m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpdpbsud512((__v16si)__W, (__v64qi)__A,
                                             (__v64qu)__B);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Merging
///    mask \a __U is used to determine if given element should be taken from
///    \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := Signed(SignExtend16(__A.byte[4*j]) *
///                             ZeroExtend16(__B.byte[4*j]))
///         tmp2.word := Signed(SignExtend16(__A.byte[4*j+1]) *
///                             ZeroExtend16(__B.byte[4*j+1]))
///         tmp3.word := Signed(SignExtend16(__A.byte[4*j+2]) *
///                             ZeroExtend16(__B.byte[4*j+2]))
///         tmp4.word := Signed(SignExtend16(__A.byte[4*j+3]) *
///                             ZeroExtend16(__B.byte[4*j+3]))
///         dst.dword[j] := __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4
///     ELSE
///         dst.dword[j] := __W.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUD instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_dpbsud_epi32(__m512i __W, __mmask16 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbsud_epi32(__W, __A, __B), (__v16si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Zeroing
///    mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := Signed(SignExtend16(__A.byte[4*j]) *
///                             ZeroExtend16(__B.byte[4*j]))
///         tmp2.word := Signed(SignExtend16(__A.byte[4*j+1]) *
///                             ZeroExtend16(__B.byte[4*j+1]))
///         tmp3.word := Signed(SignExtend16(__A.byte[4*j+2]) *
///                             ZeroExtend16(__B.byte[4*j+2]))
///         tmp4.word := Signed(SignExtend16(__A.byte[4*j+3]) *
///                             ZeroExtend16(__B.byte[4*j+3]))
///         dst.dword[j] := __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUD instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpbsud_epi32(
    __mmask16 __U, __m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbsud_epi32(__W, __A, __B),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.word := Signed(SignExtend16(__A.byte[4*j]) *
///                         ZeroExtend16(__B.byte[4*j]))
///     tmp2.word := Signed(SignExtend16(__A.byte[4*j+1]) *
///                         ZeroExtend16(__B.byte[4*j+1]))
///     tmp3.word := Signed(SignExtend16(__A.byte[4*j+2]) *
///                         ZeroExtend16(__B.byte[4*j+2]))
///     tmp4.word := Signed(SignExtend16(__A.byte[4*j+3]) *
///                         ZeroExtend16(__B.byte[4*j+3]))
///     dst.dword[j] := SIGNED_DWORD_SATURATE(
///         __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4)
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUDS instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpbsuds_epi32(__m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpdpbsuds512((__v16si)__W, (__v64qi)__A,
                                              (__v64qu)__B);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := Signed(SignExtend16(__A.byte[4*j]) *
///                             ZeroExtend16(__B.byte[4*j]))
///         tmp2.word := Signed(SignExtend16(__A.byte[4*j+1]) *
///                             ZeroExtend16(__B.byte[4*j+1]))
///         tmp3.word := Signed(SignExtend16(__A.byte[4*j+2]) *
///                             ZeroExtend16(__B.byte[4*j+2]))
///         tmp4.word := Signed(SignExtend16(__A.byte[4*j+3]) *
///                             ZeroExtend16(__B.byte[4*j+3]))
///         dst.dword[j] := SIGNED_DWORD_SATURATE(
///             __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4)
///     ELSE
///         dst.dword[j] := __W.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUDS instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_mask_dpbsuds_epi32(
    __m512i __W, __mmask16 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbsuds_epi32(__W, __A, __B), (__v16si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := Signed(SignExtend16(__A.byte[4*j]) *
///                             ZeroExtend16(__B.byte[4*j]))
///         tmp2.word := Signed(SignExtend16(__A.byte[4*j+1]) *
///                             ZeroExtend16(__B.byte[4*j+1]))
///         tmp3.word := Signed(SignExtend16(__A.byte[4*j+2]) *
///                             ZeroExtend16(__B.byte[4*j+2]))
///         tmp4.word := Signed(SignExtend16(__A.byte[4*j+3]) *
///                             ZeroExtend16(__B.byte[4*j+3]))
///         dst.dword[j] := SIGNED_DWORD_SATURATE(
///             __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4)
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUDS instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpbsuds_epi32(
    __mmask16 __U, __m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbsuds_epi32(__W, __A, __B),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W, and store the packed 32-bit
///    results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.word := ZeroExtend16(__A.byte[4*j]) *
///                  ZeroExtend16(__B.byte[4*j])
///     tmp2.word := ZeroExtend16(__A.byte[4*j+1]) *
///                  ZeroExtend16(__B.byte[4*j+1])
///     tmp3.word := ZeroExtend16(__A.byte[4*j+2]) *
///                  ZeroExtend16(__B.byte[4*j+2])
///     tmp4.word := ZeroExtend16(__A.byte[4*j+3]) *
///                  ZeroExtend16(__B.byte[4*j+3])
///     dst.dword[j] := __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUD instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x unsigned char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpbuud_epi32(__m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpdpbuud512((__v16si)__W, (__v64qu)__A,
                                             (__v64qu)__B);
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := ZeroExtend16(__A.byte[4*j]) *
///                      ZeroExtend16(__B.byte[4*j])
///         tmp2.word := ZeroExtend16(__A.byte[4*j+1]) *
///                      ZeroExtend16(__B.byte[4*j+1])
///         tmp3.word := ZeroExtend16(__A.byte[4*j+2]) *
///                      ZeroExtend16(__B.byte[4*j+2])
///         tmp4.word := ZeroExtend16(__A.byte[4*j+3]) *
///                      ZeroExtend16(__B.byte[4*j+3])
///         dst.dword[j] := __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4
///     ELSE
///         dst.dword[j] := __W.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUD instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 512-bit vector of [64 x unsigned char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_dpbuud_epi32(__m512i __W, __mmask16 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbuud_epi32(__W, __A, __B), (__v16si)__W);
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := ZeroExtend16(__A.byte[4*j]) *
///                      ZeroExtend16(__B.byte[4*j])
///         tmp2.word := ZeroExtend16(__A.byte[4*j+1]) *
///                      ZeroExtend16(__B.byte[4*j+1])
///         tmp3.word := ZeroExtend16(__A.byte[4*j+2]) *
///                      ZeroExtend16(__B.byte[4*j+2])
///         tmp4.word := ZeroExtend16(__A.byte[4*j+3]) *
///                      ZeroExtend16(__B.byte[4*j+3])
///         dst.dword[j] := __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUD instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x unsigned char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpbuud_epi32(
    __mmask16 __U, __m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbuud_epi32(__W, __A, __B),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W with unsigned saturation, and
///    store the packed 32-bit results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.word := ZeroExtend16(__A.byte[4*j]) *
///                  ZeroExtend16(__B.byte[4*j])
///     tmp2.word := ZeroExtend16(__A.byte[4*j+1]) *
///                  ZeroExtend16(__B.byte[4*j+1])
///     tmp3.word := ZeroExtend16(__A.byte[4*j+2]) *
///                  ZeroExtend16(__B.byte[4*j+2])
///     tmp4.word := ZeroExtend16(__A.byte[4*j+3]) *
///                  ZeroExtend16(__B.byte[4*j+3])
///     dst.dword[j] := UNSIGNED_DWORD_SATURATE(
///         __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4)
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUDS instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x unsigned char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpbuuds_epi32(__m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpdpbuuds512((__v16si)__W, (__v64qu)__A,
                                              (__v64qu)__B);
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := ZeroExtend16(__A.byte[4*j]) *
///                      ZeroExtend16(__B.byte[4*j])
///         tmp2.word := ZeroExtend16(__A.byte[4*j+1]) *
///                      ZeroExtend16(__B.byte[4*j+1])
///         tmp3.word := ZeroExtend16(__A.byte[4*j+2]) *
///                      ZeroExtend16(__B.byte[4*j+2])
///         tmp4.word := ZeroExtend16(__A.byte[4*j+3]) *
///                      ZeroExtend16(__B.byte[4*j+3])
///         dst.dword[j] := UNSIGNED_DWORD_SATURATE(
///             __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4)
///     ELSE
///         dst.dword[j] := __W.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUDS instruction.
///
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 512-bit vector of [64 x unsigned char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_mask_dpbuuds_epi32(
    __m512i __W, __mmask16 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbuuds_epi32(__W, __A, __B), (__v16si)__W);
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.word := ZeroExtend16(__A.byte[4*j]) *
///                      ZeroExtend16(__B.byte[4*j])
///         tmp2.word := ZeroExtend16(__A.byte[4*j+1]) *
///                      ZeroExtend16(__B.byte[4*j+1])
///         tmp3.word := ZeroExtend16(__A.byte[4*j+2]) *
///                      ZeroExtend16(__B.byte[4*j+2])
///         tmp4.word := ZeroExtend16(__A.byte[4*j+3]) *
///                      ZeroExtend16(__B.byte[4*j+3])
///         dst.dword[j] := UNSIGNED_DWORD_SATURATE(
///             __W.dword[j] + tmp1 + tmp2 + tmp3 + tmp4)
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUDS instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __W
///    A 512-bit vector of [16 x int].
/// \param __A
///    A 512-bit vector of [64 x unsigned char].
/// \param __B
///    A 512-bit vector of [64 x unsigned char].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpbuuds_epi32(
    __mmask16 __U, __m512i __W, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectd_512(
      __U, (__v16si)_mm512_dpbuuds_epi32(__W, __A, __B),
      (__v16si)_mm512_setzero_si512());
}

/* VNNI INT16 */
/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.dword := SignExtend32(__B.word[2*j]) *
///                   ZeroExtend32(__C.word[2*j])
///     tmp2.dword := SignExtend32(__B.word[2*j+1]) *
///                   ZeroExtend32(__C.word[2*j+1])
///     dst.dword[j] := __A.dword[j] + tmp1 + tmp2
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUD instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpwsud_epi32(__m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_vpdpwsud512((__v16si)__A, (__v32hi)__B,
                                             (__v32hu)__C);
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := SignExtend32(__B.word[2*j]) *
///                       ZeroExtend32(__C.word[2*j])
///         tmp2.dword := SignExtend32(__B.word[2*j+1]) *
///                       ZeroExtend32(__C.word[2*j+1])
///         dst.dword[j] := __A.dword[j] + tmp1 + tmp2
///     ELSE
///         dst.dword[j] := __A.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUD instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __B
///    A 512-bit vector of [32 x short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __A is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_dpwsud_epi32(__m512i __A, __mmask16 __U, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwsud_epi32(__A, __B, __C),
      (__v16si)__A);
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := SignExtend32(__B.word[2*j]) *
///                       ZeroExtend32(__C.word[2*j])
///         tmp2.dword := SignExtend32(__B.word[2*j+1]) *
///                       ZeroExtend32(__C.word[2*j+1])
///         dst.dword[j] := __A.dword[j] + tmp1 + tmp2
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUD instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpwsud_epi32(
    __mmask16 __U, __m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwsud_epi32(__A, __B, __C),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.dword := SignExtend32(__B.word[2*j]) *
///                   ZeroExtend32(__C.word[2*j])
///     tmp2.dword := SignExtend32(__B.word[2*j+1]) *
///                   ZeroExtend32(__C.word[2*j+1])
///     dst.dword[j] := SIGNED_DWORD_SATURATE(__A.dword[j] + tmp1 + tmp2)
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUDS instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpwsuds_epi32(__m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_vpdpwsuds512((__v16si)__A, (__v32hi)__B,
                                              (__v32hu)__C);
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := SignExtend32(__B.word[2*j]) *
///                       ZeroExtend32(__C.word[2*j])
///         tmp2.dword := SignExtend32(__B.word[2*j+1]) *
///                       ZeroExtend32(__C.word[2*j+1])
///         dst.dword[j] := SIGNED_DWORD_SATURATE(__A.dword[j] + tmp1 + tmp2)
///     ELSE
///         dst.dword[j] := __A.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUDS instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __B
///    A 512-bit vector of [32 x short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __A is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_mask_dpwsuds_epi32(
    __m512i __A, __mmask16 __U, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwsuds_epi32(__A, __B, __C),
      (__v16si)__A);
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := SignExtend32(__B.word[2*j]) *
///                       ZeroExtend32(__C.word[2*j])
///         tmp2.dword := SignExtend32(__B.word[2*j+1]) *
///                       ZeroExtend32(__C.word[2*j+1])
///         dst.dword[j] := SIGNED_DWORD_SATURATE(__A.dword[j] + tmp1 + tmp2)
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUDS instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpwsuds_epi32(
    __mmask16 __U, __m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwsuds_epi32(__A, __B, __C),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                   SignExtend32(__C.word[2*j])
///     tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                   SignExtend32(__C.word[2*j+1])
///     dst.dword[j] := __A.dword[j] + tmp1 + tmp2
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSD instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x short].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpwusd_epi32(__m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_vpdpwusd512((__v16si)__A, (__v32hu)__B,
                                             (__v32hi)__C);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                       SignExtend32(__C.word[2*j])
///         tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                       SignExtend32(__C.word[2*j+1])
///         dst.dword[j] := __A.dword[j] + tmp1 + tmp2
///     ELSE
///         dst.dword[j] := __A.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSD instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __A is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_dpwusd_epi32(__m512i __A, __mmask16 __U, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwusd_epi32(__A, __B, __C),
      (__v16si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                       SignExtend32(__C.word[2*j])
///         tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                       SignExtend32(__C.word[2*j+1])
///         dst.dword[j] := __A.dword[j] + tmp1 + tmp2
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSD instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpwusd_epi32(
    __mmask16 __U, __m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwusd_epi32(__A, __B, __C),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                   SignExtend32(__C.word[2*j])
///     tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                   SignExtend32(__C.word[2*j+1])
///     dst.dword[j] := SIGNED_DWORD_SATURATE(__A.dword[j] + tmp1 + tmp2)
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSDS instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x short].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpwusds_epi32(__m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_vpdpwusds512((__v16si)__A, (__v32hu)__B,
                                              (__v32hi)__C);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                       SignExtend32(__C.word[2*j])
///         tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                       SignExtend32(__C.word[2*j+1])
///         dst.dword[j] := SIGNED_DWORD_SATURATE(__A.dword[j] + tmp1 + tmp2)
///     ELSE
///         dst.dword[j] := __A.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSDS instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __A is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_mask_dpwusds_epi32(
    __m512i __A, __mmask16 __U, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwusds_epi32(__A, __B, __C),
      (__v16si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                       SignExtend32(__C.word[2*j])
///         tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                       SignExtend32(__C.word[2*j+1])
///         dst.dword[j] := SIGNED_DWORD_SATURATE(__A.dword[j] + tmp1 + tmp2)
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSDS instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpwusds_epi32(
    __mmask16 __U, __m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwusds_epi32(__A, __B, __C),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                   ZeroExtend32(__C.word[2*j])
///     tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                   ZeroExtend32(__C.word[2*j+1])
///     dst.dword[j] := __A.dword[j] + tmp1 + tmp2
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUD instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpwuud_epi32(__m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_vpdpwuud512((__v16si)__A, (__v32hu)__B,
                                             (__v32hu)__C);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                       ZeroExtend32(__C.word[2*j])
///         tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                       ZeroExtend32(__C.word[2*j+1])
///         dst.dword[j] := __A.dword[j] + tmp1 + tmp2
///     ELSE
///         dst.dword[j] := __A.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUD instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __A is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_dpwuud_epi32(__m512i __A, __mmask16 __U, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwuud_epi32(__A, __B, __C),
      (__v16si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                       ZeroExtend32(__C.word[2*j])
///         tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                       ZeroExtend32(__C.word[2*j+1])
///         dst.dword[j] := __A.dword[j] + tmp1 + tmp2
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUD instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpwuud_epi32(
    __mmask16 __U, __m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwuud_epi32(__A, __B, __C),
      (__v16si)_mm512_setzero_si512());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with unsigned saturation, and
///    store the packed 32-bit results in \a dst.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                   ZeroExtend32(__C.word[2*j])
///     tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                   ZeroExtend32(__C.word[2*j+1])
///     dst.dword[j] := UNSIGNED_DWORD_SATURATE(__A.dword[j] + tmp1 + tmp2)
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUDS instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int].
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_dpwuuds_epi32(__m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_vpdpwuuds512((__v16si)__A, (__v32hu)__B,
                                              (__v32hu)__C);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                       ZeroExtend32(__C.word[2*j])
///         tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                       ZeroExtend32(__C.word[2*j+1])
///         dst.dword[j] := UNSIGNED_DWORD_SATURATE(__A.dword[j] + tmp1 + tmp2)
///     ELSE
///         dst.dword[j] := __A.dword[j]
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUDS instruction.
///
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __U
///    A 16-bit merging mask.
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element from \a __A is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_mask_dpwuuds_epi32(
    __m512i __A, __mmask16 __U, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwuuds_epi32(__A, __B, __C),
      (__v16si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 15
///     IF __U[j]
///         tmp1.dword := ZeroExtend32(__B.word[2*j]) *
///                       ZeroExtend32(__C.word[2*j])
///         tmp2.dword := ZeroExtend32(__B.word[2*j+1]) *
///                       ZeroExtend32(__C.word[2*j+1])
///         dst.dword[j] := UNSIGNED_DWORD_SATURATE(__A.dword[j] + tmp1 + tmp2)
///     ELSE
///         dst.dword[j] := 0
///     FI
/// ENDFOR
/// dst[MAX:512] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUDS instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [16 x int].
/// \param __B
///    A 512-bit vector of [32 x unsigned short].
/// \param __C
///    A 512-bit vector of [32 x unsigned short].
/// \returns
///    A 512-bit vector of [16 x int]. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512 _mm512_maskz_dpwuuds_epi32(
    __mmask16 __U, __m512i __A, __m512i __B, __m512i __C) {
  return (__m512i)__builtin_ia32_selectd_512(
      (__mmask16)__U, (__v16si)_mm512_dpwuuds_epi32(__A, __B, __C),
      (__v16si)_mm512_setzero_si512());
}

#undef __DEFAULT_FN_ATTRS512

#endif // __AVX10V1AUX_512INTRIN_H
#endif // __SSE2__
