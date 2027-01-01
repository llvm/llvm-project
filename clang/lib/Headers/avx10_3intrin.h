/*===---------------- avx10_3intrin.h - AVX10.3 intrinsics -----------------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===-----------------------------------------------------------------------===
 */
#ifndef __IMMINTRIN_H
#error "Never use <avx10_3intrin.h> directly; include <immintrin.h> instead."
#endif // __IMMINTRIN_H

#ifdef __SSE2__

#ifndef __AVX10_3INTRIN_H
#define __AVX10_3INTRIN_H

#define __DEFAULT_FN_ATTRS128                                                  \
  __attribute__((__always_inline__, __nodebug__, __target__("avx10.3"),        \
                 __min_vector_width__(128)))
#define __DEFAULT_FN_ATTRS256                                                  \
  __attribute__((__always_inline__, __nodebug__, __target__("avx10.3"),        \
                 __min_vector_width__(256)))
#define __DEFAULT_FN_ATTRS512                                                  \
  __attribute__((__always_inline__, __nodebug__, __target__("avx10.3"),        \
                 __min_vector_width__(512)))

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf4[i] := convert_fp16_to_bf4_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:32] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF4S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector whose lower 32 bits hold [8 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvts_ph_bf4(__m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf4s_128((__v8hf)__A);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf4[i] := convert_fp16_to_bf4_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF4S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_ph_bf4(__m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf4s_256((__v16hf)__A);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf4[i] := convert_fp16_to_bf4_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF4S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 128-bit vector of [32 x bf4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS512
_mm512_cvts_ph_bf4(__m512h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf4s_512((__v32hf)__A);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to packed signed 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.int4[i] := convert_fp16_to_int4_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:32] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2SNS instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector whose lower 32 bits hold [8 x int4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvts_ph_epi4(__m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2sns_128((__v8hf)__A);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to packed signed 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.int4[i] := convert_fp16_to_int4_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2SNS instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x int4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_ph_epi4(__m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2sns_256((__v16hf)__A);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to packed signed 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.int4[i] := convert_fp16_to_int4_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2SNS instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 128-bit vector of [32 x int4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS512
_mm512_cvts_ph_epi4(__m512h __A) {
  return (__m128i)__builtin_ia32_vcvtph2sns_512((__v32hf)__A);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to packed unsigned 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.uint4[i] := convert_fp16_to_uint4_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:32] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2UNS instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector whose lower 32 bits hold [8 x uint4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvts_ph_epu4(__m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2uns_128((__v8hf)__A);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to packed unsigned 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.uint4[i] := convert_fp16_to_uint4_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2UNS instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x uint4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_ph_epu4(__m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2uns_256((__v16hf)__A);
}

/// Convert 512-bit vector \a __A containing packed FP16 floating-point elements
///    to packed unsigned 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.uint4[i] := convert_fp16_to_uint4_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2UNS instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 128-bit vector of [32 x uint4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS512
_mm512_cvts_ph_epu4(__m512h __A) {
  return (__m128i)__builtin_ia32_vcvtph2uns_512((__v32hf)__A);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed FP16
///    floating-point elements to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.bf4[i] := convert_fp16_to_bf4_saturate(__B.fp16[i])
///   ELSE
///     dst.bf4[i] := convert_fp16_to_bf4_saturate(__A.fp16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF4S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 128-bit vector of [8 x fp16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvts_2ph_bf4(__m128h __A,
                                                                 __m128h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2bf4s_128((__v8hf)__A, (__v8hf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed FP16
///    floating-point elements to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.bf4[i] := convert_fp16_to_bf4_saturate(__B.fp16[i])
///   ELSE
///     dst.bf4[i] := convert_fp16_to_bf4_saturate(__A.fp16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF4S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 256-bit vector of [16 x fp16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector of [32 x bf4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_2ph_bf4(__m256h __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2bf4s_256((__v16hf)__A, (__v16hf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed FP16
///    floating-point elements to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.bf4[i] := convert_fp16_to_bf4_saturate(__B.fp16[i])
///   ELSE
///     dst.bf4[i] := convert_fp16_to_bf4_saturate(__A.fp16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF4S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 512-bit vector of [32 x fp16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 256-bit vector of [64 x bf4] containing the converted elements.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_2ph_bf4(__m512h __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvt2ph2bf4s_512((__v32hf)__A, (__v32hf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed FP16
///    floating-point elements to packed signed 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.int4[i] := convert_fp16_to_int4_saturate(__B.fp16[i])
///   ELSE
///     dst.int4[i] := convert_fp16_to_int4_saturate(__A.fp16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2SNS instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 128-bit vector of [8 x fp16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x int4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvts_2ph_epi4(__m128h __A,
                                                                  __m128h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2sns_128((__v8hf)__A, (__v8hf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed FP16
///    floating-point elements to packed signed 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.int4[i] := convert_fp16_to_int4_saturate(__B.fp16[i])
///   ELSE
///     dst.int4[i] := convert_fp16_to_int4_saturate(__A.fp16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2SNS instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 256-bit vector of [16 x fp16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector of [32 x int4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_2ph_epi4(__m256h __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2sns_256((__v16hf)__A, (__v16hf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed FP16
///    floating-point elements to packed signed 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.int4[i] := convert_fp16_to_int4_saturate(__B.fp16[i])
///   ELSE
///     dst.int4[i] := convert_fp16_to_int4_saturate(__A.fp16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2SNS instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 512-bit vector of [32 x fp16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 256-bit vector of [64 x int4] containing the converted elements.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_2ph_epi4(__m512h __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvt2ph2sns_512((__v32hf)__A, (__v32hf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed FP16
///    floating-point elements to packed unsigned 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.uint4[i] := convert_fp16_to_uint4_saturate(__B.fp16[i])
///   ELSE
///     dst.uint4[i] := convert_fp16_to_uint4_saturate(__A.fp16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2UNS instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 128-bit vector of [8 x fp16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x uint4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvts_2ph_epu4(__m128h __A,
                                                                  __m128h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2uns_128((__v8hf)__A, (__v8hf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed FP16
///    floating-point elements to packed unsigned 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.uint4[i] := convert_fp16_to_uint4_saturate(__B.fp16[i])
///   ELSE
///     dst.uint4[i] := convert_fp16_to_uint4_saturate(__A.fp16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2UNS instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 256-bit vector of [16 x fp16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector of [32 x uint4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_2ph_epu4(__m256h __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2uns_256((__v16hf)__A, (__v16hf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed FP16
///    floating-point elements to packed unsigned 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.uint4[i] := convert_fp16_to_uint4_saturate(__B.fp16[i])
///   ELSE
///     dst.uint4[i] := convert_fp16_to_uint4_saturate(__A.fp16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2UNS instruction.
///
/// \param __A
///    A 512-bit vector of [32 x fp16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 512-bit vector of [32 x fp16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 256-bit vector of [64 x uint4] containing the converted elements.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_2ph_epu4(__m512h __A, __m512h __B) {
  return (__m256i)__builtin_ia32_vcvt2ph2uns_512((__v32hf)__A, (__v32hf)__B);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to packed FP4 E2M1 elements with saturation, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf4[i] := convert_fp16_to_bf4_bias_saturate(__A.byte[2 * i],
///                                                   __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:32] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF4S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x i16]. The lower 8 bits of each element hold the
///    conversion bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector whose lower 32 bits hold [8 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_biasph_bf4(__m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf4s_128((__v8hu)__A, (__v8hf)__B);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to packed FP4 E2M1 elements with saturation, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf4[i] := convert_fp16_to_bf4_bias_saturate(__A.byte[2 * i],
///                                                   __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF4S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x i16]. The lower 8 bits of each element hold the
///    conversion bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_biasph_bf4(__m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf4s_256((__v16hu)__A,
                                                     (__v16hf)__B);
}

/// Convert 512-bit vector \a __B containing packed FP16 floating-point elements
///    to packed FP4 E2M1 elements with saturation, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf4[i] := convert_fp16_to_bf4_bias_saturate(__A.byte[2 * i],
///                                                   __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF4S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x i16]. The lower 8 bits of each element hold the
///    conversion bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x fp16].
/// \returns
///    A 128-bit vector of [32 x bf4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS512
_mm512_cvts_biasph_bf4(__m512i __A, __m512h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf4s_512((__v32hu)__A,
                                                     (__v32hf)__B);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf4[i] := convert_bf16_to_bf4_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:32] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF4S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector whose lower 32 bits hold [8 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_bf16_bf4(__m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf4s_128((__v8bf)__A);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf4[i] := convert_bf16_to_bf4_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF4S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_bf16_bf4(__m256bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf4s_256((__v16bf)__A);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf4[i] := convert_bf16_to_bf4_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF4S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 128-bit vector of [32 x bf4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS512
_mm512_cvts_bf16_bf4(__m512bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf4s_512((__v32bf)__A);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to packed signed 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.int4[i] := convert_bf16_to_int4_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:32] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162SNS instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector whose lower 32 bits hold [8 x int4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_bf16_epi4(__m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162sns_128((__v8bf)__A);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to packed signed 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.int4[i] := convert_bf16_to_int4_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162SNS instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x int4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_bf16_epi4(__m256bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162sns_256((__v16bf)__A);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to packed signed 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.int4[i] := convert_bf16_to_int4_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162SNS instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 128-bit vector of [32 x int4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS512
_mm512_cvts_bf16_epi4(__m512bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162sns_512((__v32bf)__A);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to packed unsigned 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.uint4[i] := convert_bf16_to_uint4_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:32] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UNS instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector whose lower 32 bits hold [8 x uint4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_bf16_epu4(__m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uns_128((__v8bf)__A);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to packed unsigned 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.uint4[i] := convert_bf16_to_uint4_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UNS instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x uint4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_bf16_epu4(__m256bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uns_256((__v16bf)__A);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to packed unsigned 4-bit integer elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.uint4[i] := convert_bf16_to_uint4_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UNS instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 128-bit vector of [32 x uint4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS512
_mm512_cvts_bf16_epu4(__m512bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uns_512((__v32bf)__A);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.bf4[i] := convert_bf16_to_bf4_saturate(__B.bf16[i])
///   ELSE
///     dst.bf4[i] := convert_bf16_to_bf4_saturate(__A.bf16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF4S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 128-bit vector of [8 x bf16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_2bf16_bf4(__m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162bf4s_128((__v8bf)__A, (__v8bf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.bf4[i] := convert_bf16_to_bf4_saturate(__B.bf16[i])
///   ELSE
///     dst.bf4[i] := convert_bf16_to_bf4_saturate(__A.bf16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF4S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 256-bit vector of [16 x bf16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector of [32 x bf4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_2bf16_bf4(__m256bh __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162bf4s_256((__v16bf)__A, (__v16bf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to packed FP4 E2M1 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.bf4[i] := convert_bf16_to_bf4_saturate(__B.bf16[i])
///   ELSE
///     dst.bf4[i] := convert_bf16_to_bf4_saturate(__A.bf16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF4S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 512-bit vector of [32 x bf16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 256-bit vector of [64 x bf4] containing the converted elements.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_2bf16_bf4(__m512bh __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_vcvt2bf162bf4s_512((__v32bf)__A, (__v32bf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to packed signed 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.int4[i] := convert_bf16_to_int4_saturate(__B.bf16[i])
///   ELSE
///     dst.int4[i] := convert_bf16_to_int4_saturate(__A.bf16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162SNS instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 128-bit vector of [8 x bf16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x int4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_2bf16_epi4(__m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162sns_128((__v8bf)__A, (__v8bf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to packed signed 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.int4[i] := convert_bf16_to_int4_saturate(__B.bf16[i])
///   ELSE
///     dst.int4[i] := convert_bf16_to_int4_saturate(__A.bf16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162SNS instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 256-bit vector of [16 x bf16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector of [32 x int4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_2bf16_epi4(__m256bh __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162sns_256((__v16bf)__A, (__v16bf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to packed signed 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.int4[i] := convert_bf16_to_int4_saturate(__B.bf16[i])
///   ELSE
///     dst.int4[i] := convert_bf16_to_int4_saturate(__A.bf16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162SNS instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 512-bit vector of [32 x bf16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 256-bit vector of [64 x int4] containing the converted elements.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_2bf16_epi4(__m512bh __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_vcvt2bf162sns_512((__v32bf)__A, (__v32bf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to packed unsigned 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.uint4[i] := convert_bf16_to_uint4_saturate(__B.bf16[i])
///   ELSE
///     dst.uint4[i] := convert_bf16_to_uint4_saturate(__A.bf16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UNS instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 128-bit vector of [8 x bf16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x uint4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_2bf16_epu4(__m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162uns_128((__v8bf)__A, (__v8bf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to packed unsigned 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.uint4[i] := convert_bf16_to_uint4_saturate(__B.bf16[i])
///   ELSE
///     dst.uint4[i] := convert_bf16_to_uint4_saturate(__A.bf16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UNS instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 256-bit vector of [16 x bf16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 128-bit vector of [32 x uint4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_2bf16_epu4(__m256bh __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162uns_256((__v16bf)__A, (__v16bf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to packed unsigned 4-bit integer elements with
///    saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.uint4[i] := convert_bf16_to_uint4_saturate(__B.bf16[i])
///   ELSE
///     dst.uint4[i] := convert_bf16_to_uint4_saturate(__A.bf16[i - 32])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UNS instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16]. Its converted elements form the upper
///    half of the result.
/// \param __B
///    A 512-bit vector of [32 x bf16]. Its converted elements form the lower
///    half of the result.
/// \returns
///    A 256-bit vector of [64 x uint4] containing the converted elements.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_2bf16_epu4(__m512bh __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_vcvt2bf162uns_512((__v32bf)__A, (__v32bf)__B);
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to packed FP4 E2M1 elements with saturation, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf4[i] := convert_bf16_to_bf4_bias_saturate(__A.byte[2 * i],
///                                                   __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:32] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF4S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x i16]. The lower 8 bits of each element hold the
///    conversion bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector whose lower 32 bits hold [8 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_biasbf16_bf4(__m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf4s_128((__v8hu)__A,
                                                       (__v8bf)__B);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to packed FP4 E2M1 elements with saturation, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf4[i] := convert_bf16_to_bf4_bias_saturate(__A.byte[2 * i],
///                                                   __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF4S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x i16]. The lower 8 bits of each element hold the
///    conversion bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector whose lower 64 bits hold [16 x bf4] containing the
///    converted elements; upper bits are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_biasbf16_bf4(__m256i __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf4s_256((__v16hu)__A,
                                                       (__v16bf)__B);
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to packed FP4 E2M1 elements with saturation, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf4[i] := convert_bf16_to_bf4_bias_saturate(__A.byte[2 * i],
///                                                   __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF4S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x i16]. The lower 8 bits of each element hold the
///    conversion bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 128-bit vector of [32 x bf4] containing the converted elements.
static __inline__ __m128i __DEFAULT_FN_ATTRS512
_mm512_cvts_biasbf16_bf4(__m512i __A, __m512bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf4s_512((__v32hu)__A,
                                                       (__v32bf)__B);
}

/// Interleave the 8-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 8 to 15 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i % 2 == 0
///     dst.int8[i] := __A.int8[8 + i / 2]
///   ELSE
///     dst.int8[i] := __B.int8[8 + i / 2]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHB instruction.
///
/// \param __A
///    A 128-bit vector of [16 x i8].
/// \param __B
///    A 128-bit vector of [16 x i8].
/// \returns
///    A 128-bit vector of [16 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_interleavehi_epi8(__m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_vpinterleavehb128((__v16qi)(__A),
                                                   (__v16qi)(__B));
}

/// Interleave the 8-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 8 to 15 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[8 + i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[8 + i / 2]
///     FI
///   ELSE
///     dst.int8[i] := __W.int8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHB instruction.
///
/// \param __W
///    A 128-bit vector of [16 x i8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x i8].
/// \param __B
///    A 128-bit vector of [16 x i8].
/// \returns
///    A 128-bit vector of [16 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_interleavehi_epi8(__m128i __W, __mmask16 __U, __m128i __A,
                           __m128i __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      __U, __builtin_ia32_vpinterleavehb128((__v16qi)(__A), (__v16qi)(__B)),
      (__v16qi)(__W));
}

/// Interleave the 8-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 8 to 15 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[8 + i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[8 + i / 2]
///     FI
///   ELSE
///     dst.int8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHB instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [16 x i8].
/// \param __B
///    A 128-bit vector of [16 x i8].
/// \returns
///    A 128-bit vector of [16 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_interleavehi_epi8(__mmask16 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      __U, __builtin_ia32_vpinterleavehb128((__v16qi)(__A), (__v16qi)(__B)),
      (__v16qi)_mm_setzero_si128());
}

/// Interleave the 8-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 16 to 31 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i % 2 == 0
///     dst.int8[i] := __A.int8[16 + i / 2]
///   ELSE
///     dst.int8[i] := __B.int8[16 + i / 2]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHB instruction.
///
/// \param __A
///    A 256-bit vector of [32 x i8].
/// \param __B
///    A 256-bit vector of [32 x i8].
/// \returns
///    A 256-bit vector of [32 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_interleavehi_epi8(__m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_vpinterleavehb256((__v32qi)(__A),
                                                   (__v32qi)(__B));
}

/// Interleave the 8-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 16 to 31 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[16 + i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[16 + i / 2]
///     FI
///   ELSE
///     dst.int8[i] := __W.int8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHB instruction.
///
/// \param __W
///    A 256-bit vector of [32 x i8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x i8].
/// \param __B
///    A 256-bit vector of [32 x i8].
/// \returns
///    A 256-bit vector of [32 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_interleavehi_epi8(__m256i __W, __mmask32 __U, __m256i __A,
                              __m256i __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      __U, __builtin_ia32_vpinterleavehb256((__v32qi)(__A), (__v32qi)(__B)),
      (__v32qi)(__W));
}

/// Interleave the 8-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 16 to 31 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[16 + i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[16 + i / 2]
///     FI
///   ELSE
///     dst.int8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHB instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [32 x i8].
/// \param __B
///    A 256-bit vector of [32 x i8].
/// \returns
///    A 256-bit vector of [32 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_interleavehi_epi8(__mmask32 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      __U, __builtin_ia32_vpinterleavehb256((__v32qi)(__A), (__v32qi)(__B)),
      (__v32qi)_mm256_setzero_si256());
}

/// Interleave the 8-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 32 to 63 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i % 2 == 0
///     dst.int8[i] := __A.int8[32 + i / 2]
///   ELSE
///     dst.int8[i] := __B.int8[32 + i / 2]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHB instruction.
///
/// \param __A
///    A 512-bit vector of [64 x i8].
/// \param __B
///    A 512-bit vector of [64 x i8].
/// \returns
///    A 512-bit vector of [64 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_interleavehi_epi8(__m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpinterleavehb512((__v64qi)(__A),
                                                   (__v64qi)(__B));
}

/// Interleave the 8-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 32 to 63 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[32 + i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[32 + i / 2]
///     FI
///   ELSE
///     dst.int8[i] := __W.int8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHB instruction.
///
/// \param __W
///    A 512-bit vector of [64 x i8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [64 x i8].
/// \param __B
///    A 512-bit vector of [64 x i8].
/// \returns
///    A 512-bit vector of [64 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_interleavehi_epi8(__m512i __W, __mmask64 __U, __m512i __A,
                              __m512i __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      __U, __builtin_ia32_vpinterleavehb512((__v64qi)(__A), (__v64qi)(__B)),
      (__v64qi)(__W));
}

/// Interleave the 8-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 32 to 63 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[32 + i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[32 + i / 2]
///     FI
///   ELSE
///     dst.int8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHB instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [64 x i8].
/// \param __B
///    A 512-bit vector of [64 x i8].
/// \returns
///    A 512-bit vector of [64 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_interleavehi_epi8(__mmask64 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      __U, __builtin_ia32_vpinterleavehb512((__v64qi)(__A), (__v64qi)(__B)),
      (__v64qi)_mm512_setzero_si512());
}

/// Interleave the 8-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 7 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i % 2 == 0
///     dst.int8[i] := __A.int8[i / 2]
///   ELSE
///     dst.int8[i] := __B.int8[i / 2]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELB instruction.
///
/// \param __A
///    A 128-bit vector of [16 x i8].
/// \param __B
///    A 128-bit vector of [16 x i8].
/// \returns
///    A 128-bit vector of [16 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_interleavelo_epi8(__m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_vpinterleavelb128((__v16qi)(__A),
                                                   (__v16qi)(__B));
}

/// Interleave the 8-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 7 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[i / 2]
///     FI
///   ELSE
///     dst.int8[i] := __W.int8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELB instruction.
///
/// \param __W
///    A 128-bit vector of [16 x i8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x i8].
/// \param __B
///    A 128-bit vector of [16 x i8].
/// \returns
///    A 128-bit vector of [16 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_interleavelo_epi8(__m128i __W, __mmask16 __U, __m128i __A,
                           __m128i __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      __U, __builtin_ia32_vpinterleavelb128((__v16qi)(__A), (__v16qi)(__B)),
      (__v16qi)(__W));
}

/// Interleave the 8-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 7 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[i / 2]
///     FI
///   ELSE
///     dst.int8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELB instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [16 x i8].
/// \param __B
///    A 128-bit vector of [16 x i8].
/// \returns
///    A 128-bit vector of [16 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_interleavelo_epi8(__mmask16 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      __U, __builtin_ia32_vpinterleavelb128((__v16qi)(__A), (__v16qi)(__B)),
      (__v16qi)_mm_setzero_si128());
}

/// Interleave the 8-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 15 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i % 2 == 0
///     dst.int8[i] := __A.int8[i / 2]
///   ELSE
///     dst.int8[i] := __B.int8[i / 2]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELB instruction.
///
/// \param __A
///    A 256-bit vector of [32 x i8].
/// \param __B
///    A 256-bit vector of [32 x i8].
/// \returns
///    A 256-bit vector of [32 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_interleavelo_epi8(__m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_vpinterleavelb256((__v32qi)(__A),
                                                   (__v32qi)(__B));
}

/// Interleave the 8-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 15 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[i / 2]
///     FI
///   ELSE
///     dst.int8[i] := __W.int8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELB instruction.
///
/// \param __W
///    A 256-bit vector of [32 x i8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x i8].
/// \param __B
///    A 256-bit vector of [32 x i8].
/// \returns
///    A 256-bit vector of [32 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_interleavelo_epi8(__m256i __W, __mmask32 __U, __m256i __A,
                              __m256i __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      __U, __builtin_ia32_vpinterleavelb256((__v32qi)(__A), (__v32qi)(__B)),
      (__v32qi)(__W));
}

/// Interleave the 8-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 15 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[i / 2]
///     FI
///   ELSE
///     dst.int8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELB instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [32 x i8].
/// \param __B
///    A 256-bit vector of [32 x i8].
/// \returns
///    A 256-bit vector of [32 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_interleavelo_epi8(__mmask32 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      __U, __builtin_ia32_vpinterleavelb256((__v32qi)(__A), (__v32qi)(__B)),
      (__v32qi)_mm256_setzero_si256());
}

/// Interleave the 8-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 31 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i % 2 == 0
///     dst.int8[i] := __A.int8[i / 2]
///   ELSE
///     dst.int8[i] := __B.int8[i / 2]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELB instruction.
///
/// \param __A
///    A 512-bit vector of [64 x i8].
/// \param __B
///    A 512-bit vector of [64 x i8].
/// \returns
///    A 512-bit vector of [64 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_interleavelo_epi8(__m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpinterleavelb512((__v64qi)(__A),
                                                   (__v64qi)(__B));
}

/// Interleave the 8-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 31 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[i / 2]
///     FI
///   ELSE
///     dst.int8[i] := __W.int8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELB instruction.
///
/// \param __W
///    A 512-bit vector of [64 x i8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [64 x i8].
/// \param __B
///    A 512-bit vector of [64 x i8].
/// \returns
///    A 512-bit vector of [64 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_interleavelo_epi8(__m512i __W, __mmask64 __U, __m512i __A,
                              __m512i __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      __U, __builtin_ia32_vpinterleavelb512((__v64qi)(__A), (__v64qi)(__B)),
      (__v64qi)(__W));
}

/// Interleave the 8-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 31 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int8[i] := __A.int8[i / 2]
///     ELSE
///       dst.int8[i] := __B.int8[i / 2]
///     FI
///   ELSE
///     dst.int8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELB instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [64 x i8].
/// \param __B
///    A 512-bit vector of [64 x i8].
/// \returns
///    A 512-bit vector of [64 x i8] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_interleavelo_epi8(__mmask64 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectb_512(
      __U, __builtin_ia32_vpinterleavelb512((__v64qi)(__A), (__v64qi)(__B)),
      (__v64qi)_mm512_setzero_si512());
}

/// Interleave the 16-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 4 to 7 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF i % 2 == 0
///     dst.int16[i] := __A.int16[4 + i / 2]
///   ELSE
///     dst.int16[i] := __B.int16[4 + i / 2]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHW instruction.
///
/// \param __A
///    A 128-bit vector of [8 x i16].
/// \param __B
///    A 128-bit vector of [8 x i16].
/// \returns
///    A 128-bit vector of [8 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_interleavehi_epi16(__m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_vpinterleavehw128((__v8hi)(__A),
                                                   (__v8hi)(__B));
}

/// Interleave the 16-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 4 to 7 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[4 + i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[4 + i / 2]
///     FI
///   ELSE
///     dst.int16[i] := __W.int16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHW instruction.
///
/// \param __W
///    A 128-bit vector of [8 x i16].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x i16].
/// \param __B
///    A 128-bit vector of [8 x i16].
/// \returns
///    A 128-bit vector of [8 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_interleavehi_epi16(__m128i __W, __mmask8 __U, __m128i __A,
                            __m128i __B) {
  return (__m128i)__builtin_ia32_selectw_128(
      __U, __builtin_ia32_vpinterleavehw128((__v8hi)(__A), (__v8hi)(__B)),
      (__v8hi)(__W));
}

/// Interleave the 16-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 4 to 7 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[4 + i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[4 + i / 2]
///     FI
///   ELSE
///     dst.int16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHW instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x i16].
/// \param __B
///    A 128-bit vector of [8 x i16].
/// \returns
///    A 128-bit vector of [8 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_interleavehi_epi16(__mmask8 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectw_128(
      __U, __builtin_ia32_vpinterleavehw128((__v8hi)(__A), (__v8hi)(__B)),
      (__v8hi)_mm_setzero_si128());
}

/// Interleave the 16-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 8 to 15 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i % 2 == 0
///     dst.int16[i] := __A.int16[8 + i / 2]
///   ELSE
///     dst.int16[i] := __B.int16[8 + i / 2]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHW instruction.
///
/// \param __A
///    A 256-bit vector of [16 x i16].
/// \param __B
///    A 256-bit vector of [16 x i16].
/// \returns
///    A 256-bit vector of [16 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_interleavehi_epi16(__m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_vpinterleavehw256((__v16hi)(__A),
                                                   (__v16hi)(__B));
}

/// Interleave the 16-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 8 to 15 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[8 + i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[8 + i / 2]
///     FI
///   ELSE
///     dst.int16[i] := __W.int16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHW instruction.
///
/// \param __W
///    A 256-bit vector of [16 x i16].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x i16].
/// \param __B
///    A 256-bit vector of [16 x i16].
/// \returns
///    A 256-bit vector of [16 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_interleavehi_epi16(__m256i __W, __mmask16 __U, __m256i __A,
                               __m256i __B) {
  return (__m256i)__builtin_ia32_selectw_256(
      __U, __builtin_ia32_vpinterleavehw256((__v16hi)(__A), (__v16hi)(__B)),
      (__v16hi)(__W));
}

/// Interleave the 16-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 8 to 15 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[8 + i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[8 + i / 2]
///     FI
///   ELSE
///     dst.int16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHW instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x i16].
/// \param __B
///    A 256-bit vector of [16 x i16].
/// \returns
///    A 256-bit vector of [16 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_interleavehi_epi16(__mmask16 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectw_256(
      __U, __builtin_ia32_vpinterleavehw256((__v16hi)(__A), (__v16hi)(__B)),
      (__v16hi)_mm256_setzero_si256());
}

/// Interleave the 16-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 16 to 31 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i % 2 == 0
///     dst.int16[i] := __A.int16[16 + i / 2]
///   ELSE
///     dst.int16[i] := __B.int16[16 + i / 2]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHW instruction.
///
/// \param __A
///    A 512-bit vector of [32 x i16].
/// \param __B
///    A 512-bit vector of [32 x i16].
/// \returns
///    A 512-bit vector of [32 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_interleavehi_epi16(__m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpinterleavehw512((__v32hi)(__A),
                                                   (__v32hi)(__B));
}

/// Interleave the 16-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 16 to 31 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[16 + i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[16 + i / 2]
///     FI
///   ELSE
///     dst.int16[i] := __W.int16[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHW instruction.
///
/// \param __W
///    A 512-bit vector of [32 x i16].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x i16].
/// \param __B
///    A 512-bit vector of [32 x i16].
/// \returns
///    A 512-bit vector of [32 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_interleavehi_epi16(__m512i __W, __mmask32 __U, __m512i __A,
                               __m512i __B) {
  return (__m512i)__builtin_ia32_selectw_512(
      __U, __builtin_ia32_vpinterleavehw512((__v32hi)(__A), (__v32hi)(__B)),
      (__v32hi)(__W));
}

/// Interleave the 16-bit elements from the upper halves of \a __A and \a __B,
///    i.e. the elements at indices 16 to 31 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[16 + i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[16 + i / 2]
///     FI
///   ELSE
///     dst.int16[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVEHW instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x i16].
/// \param __B
///    A 512-bit vector of [32 x i16].
/// \returns
///    A 512-bit vector of [32 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_interleavehi_epi16(__mmask32 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectw_512(
      __U, __builtin_ia32_vpinterleavehw512((__v32hi)(__A), (__v32hi)(__B)),
      (__v32hi)_mm512_setzero_si512());
}

/// Interleave the 16-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 3 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF i % 2 == 0
///     dst.int16[i] := __A.int16[i / 2]
///   ELSE
///     dst.int16[i] := __B.int16[i / 2]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELW instruction.
///
/// \param __A
///    A 128-bit vector of [8 x i16].
/// \param __B
///    A 128-bit vector of [8 x i16].
/// \returns
///    A 128-bit vector of [8 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_interleavelo_epi16(__m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_vpinterleavelw128((__v8hi)(__A),
                                                   (__v8hi)(__B));
}

/// Interleave the 16-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 3 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[i / 2]
///     FI
///   ELSE
///     dst.int16[i] := __W.int16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELW instruction.
///
/// \param __W
///    A 128-bit vector of [8 x i16].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x i16].
/// \param __B
///    A 128-bit vector of [8 x i16].
/// \returns
///    A 128-bit vector of [8 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_interleavelo_epi16(__m128i __W, __mmask8 __U, __m128i __A,
                            __m128i __B) {
  return (__m128i)__builtin_ia32_selectw_128(
      __U, __builtin_ia32_vpinterleavelw128((__v8hi)(__A), (__v8hi)(__B)),
      (__v8hi)(__W));
}

/// Interleave the 16-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 3 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[i / 2]
///     FI
///   ELSE
///     dst.int16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELW instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x i16].
/// \param __B
///    A 128-bit vector of [8 x i16].
/// \returns
///    A 128-bit vector of [8 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_interleavelo_epi16(__mmask8 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectw_128(
      __U, __builtin_ia32_vpinterleavelw128((__v8hi)(__A), (__v8hi)(__B)),
      (__v8hi)_mm_setzero_si128());
}

/// Interleave the 16-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 7 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i % 2 == 0
///     dst.int16[i] := __A.int16[i / 2]
///   ELSE
///     dst.int16[i] := __B.int16[i / 2]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELW instruction.
///
/// \param __A
///    A 256-bit vector of [16 x i16].
/// \param __B
///    A 256-bit vector of [16 x i16].
/// \returns
///    A 256-bit vector of [16 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_interleavelo_epi16(__m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_vpinterleavelw256((__v16hi)(__A),
                                                   (__v16hi)(__B));
}

/// Interleave the 16-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 7 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[i / 2]
///     FI
///   ELSE
///     dst.int16[i] := __W.int16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELW instruction.
///
/// \param __W
///    A 256-bit vector of [16 x i16].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x i16].
/// \param __B
///    A 256-bit vector of [16 x i16].
/// \returns
///    A 256-bit vector of [16 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_interleavelo_epi16(__m256i __W, __mmask16 __U, __m256i __A,
                               __m256i __B) {
  return (__m256i)__builtin_ia32_selectw_256(
      __U, __builtin_ia32_vpinterleavelw256((__v16hi)(__A), (__v16hi)(__B)),
      (__v16hi)(__W));
}

/// Interleave the 16-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 7 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[i / 2]
///     FI
///   ELSE
///     dst.int16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELW instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x i16].
/// \param __B
///    A 256-bit vector of [16 x i16].
/// \returns
///    A 256-bit vector of [16 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_interleavelo_epi16(__mmask16 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectw_256(
      __U, __builtin_ia32_vpinterleavelw256((__v16hi)(__A), (__v16hi)(__B)),
      (__v16hi)_mm256_setzero_si256());
}

/// Interleave the 16-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 15 of both source vectors.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i % 2 == 0
///     dst.int16[i] := __A.int16[i / 2]
///   ELSE
///     dst.int16[i] := __B.int16[i / 2]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELW instruction.
///
/// \param __A
///    A 512-bit vector of [32 x i16].
/// \param __B
///    A 512-bit vector of [32 x i16].
/// \returns
///    A 512-bit vector of [32 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_interleavelo_epi16(__m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_vpinterleavelw512((__v32hi)(__A),
                                                   (__v32hi)(__B));
}

/// Interleave the 16-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 15 of both source vectors, merging the
///    result with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[i / 2]
///     FI
///   ELSE
///     dst.int16[i] := __W.int16[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELW instruction.
///
/// \param __W
///    A 512-bit vector of [32 x i16].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x i16].
/// \param __B
///    A 512-bit vector of [32 x i16].
/// \returns
///    A 512-bit vector of [32 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_interleavelo_epi16(__m512i __W, __mmask32 __U, __m512i __A,
                               __m512i __B) {
  return (__m512i)__builtin_ia32_selectw_512(
      __U, __builtin_ia32_vpinterleavelw512((__v32hi)(__A), (__v32hi)(__B)),
      (__v32hi)(__W));
}

/// Interleave the 16-bit elements from the lower halves of \a __A and \a __B,
///    i.e. the elements at indices 0 to 15 of both source vectors, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i % 2 == 0
///       dst.int16[i] := __A.int16[i / 2]
///     ELSE
///       dst.int16[i] := __B.int16[i / 2]
///     FI
///   ELSE
///     dst.int16[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPINTERLEAVELW instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x i16].
/// \param __B
///    A 512-bit vector of [32 x i16].
/// \returns
///    A 512-bit vector of [32 x i16] containing the interleaved elements. The
///    elements from \a __A occupy the even indices of the result and the
///    elements from \a __B occupy the odd indices. If the corresponding mask
///    bit is not set, the element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_interleavelo_epi16(__mmask32 __U, __m512i __A, __m512i __B) {
  return (__m512i)__builtin_ia32_selectw_512(
      __U, __builtin_ia32_vpinterleavelw512((__v32hi)(__A), (__v32hi)(__B)),
      (__v32hi)_mm512_setzero_si512());
}

#undef __DEFAULT_FN_ATTRS128
#undef __DEFAULT_FN_ATTRS256
#undef __DEFAULT_FN_ATTRS512

#endif // __AVX10_3INTRIN_H
#endif // __SSE2__
