/*===--------------- avx10v1auxintrin.h - AVX10V1AUX ---------------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===-----------------------------------------------------------------------===
 */
#ifndef __IMMINTRIN_H
#error "Never use <avx10v1auxintrin.h> directly; include <immintrin.h> instead."
#endif // __IMMINTRIN_H

#ifdef __SSE2__

#ifndef __AVX10V1AUXINTRIN_H
#define __AVX10V1AUXINTRIN_H

/* Define the default attributes for the functions in this file. */
#define __DEFAULT_FN_ATTRS128                                                  \
  __attribute__((__always_inline__, __nodebug__, __target__("avx10v1aux"),     \
                 __min_vector_width__(128)))
#define __DEFAULT_FN_ATTRS256                                                  \
  __attribute__((__always_inline__, __nodebug__, __target__("avx10v1aux"),     \
                 __min_vector_width__(256)))

// clang-format off

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed
///    single-precision (32-bit) floating-point elements to a 128-bit vector
///    containing FP16 elements.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF i < 4
/// 		dst.fp16[i] := convert_fp32_to_fp16(__B.fp32[i])
/// 	ELSE
/// 		dst.fp16[i] := convert_fp32_to_fp16(__A.fp32[i - 4])
/// 	FI
///
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param __A
///    A 128-bit vector of [4 x float].
/// \param __B
///    A 128-bit vector of [4 x float].
/// \returns
///    A 128-bit vector of [8 x fp16]. Lower 4 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128h __DEFAULT_FN_ATTRS128 _mm_cvtx2ps_ph(__m128 __A,
                                                               __m128 __B) {
  return (__m128h)__builtin_ia32_vcvt2ps2phx128_mask(
      (__v4sf)__A, (__v4sf)__B, (__v8hf)_mm_setzero_ph(), (__mmask8)(-1));
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed
///    single-precision (32-bit) floating-point elements to a 128-bit vector
///    containing FP16 elements. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		IF i < 4
/// 			dst.fp16[i] := convert_fp32_to_fp16(__B.fp32[i])
/// 		ELSE
/// 			dst.fp16[i] := convert_fp32_to_fp16(__A.fp32[i - 4])
/// 		FI
/// 	ELSE
/// 		dst.fp16[i] := __W.fp16[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param __W
///    A 128-bit vector of [8 x fp16].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [4 x float].
/// \param __B
///    A 128-bit vector of [4 x float].
/// \returns
///    A 128-bit vector of [8 x fp16]. Lower elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128h __DEFAULT_FN_ATTRS128
_mm_mask_cvtx2ps_ph(__m128h __W, __mmask8 __U, __m128 __A, __m128 __B) {
  return (__m128h)__builtin_ia32_vcvt2ps2phx128_mask(
      (__v4sf)__A, (__v4sf)__B, (__v8hf)__W, (__mmask8)__U);
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed
///    single-precision (32-bit) floating-point elements to a 128-bit vector
///    containing FP16 elements. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		IF i < 4
/// 			dst.fp16[i] := convert_fp32_to_fp16(__B.fp32[i])
/// 		ELSE
/// 			dst.fp16[i] := convert_fp32_to_fp16(__A.fp32[i - 4])
/// 		FI
/// 	ELSE
/// 		dst.fp16[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [4 x float].
/// \param __B
///    A 128-bit vector of [4 x float].
/// \returns
///    A 128-bit vector of [8 x fp16]. Lower elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then zero is taken instead.
static __inline__ __m128h __DEFAULT_FN_ATTRS128
_mm_maskz_cvtx2ps_ph(__mmask8 __U, __m128 __A, __m128 __B) {
  return (__m128h)__builtin_ia32_vcvt2ps2phx128_mask(
      (__v4sf)__A, (__v4sf)__B, (__v8hf)_mm_setzero_ph(), (__mmask8)__U);
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed
///    single-precision (32-bit) floating-point elements to a 256-bit vector
///    containing FP16 elements.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF i < 8
/// 		dst.fp16[i] := convert_fp32_to_fp16(__B.fp32[i])
/// 	ELSE
/// 		dst.fp16[i] := convert_fp32_to_fp16(__A.fp32[i - 8])
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param __A
///    A 256-bit vector of [8 x float].
/// \param __B
///    A 256-bit vector of [8 x float].
/// \returns
///    A 256-bit vector of [16 x fp16]. Lower elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256h __DEFAULT_FN_ATTRS256 _mm256_cvtx2ps_ph(__m256 __A,
                                                                  __m256 __B) {
  return (__m256h)__builtin_ia32_vcvt2ps2phx256_mask(
      (__v8sf)__A, (__v8sf)__B, (__v16hf)_mm256_setzero_ph(), (__mmask16)(-1));
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed
///    single-precision (32-bit) floating-point elements to a 256-bit vector
///    containing FP16 elements. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.fp16[i] := convert_fp32_to_fp16(__B.fp32[i])
/// 		ELSE
/// 			dst.fp16[i] := convert_fp32_to_fp16(__A.fp32[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.fp16[i] := __W.fp16[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param __W
///    A 256-bit vector of [16 x fp16].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [8 x float].
/// \param __B
///    A 256-bit vector of [8 x float].
/// \returns
///    A 256-bit vector of [16 x fp16]. Lower elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256h __DEFAULT_FN_ATTRS256
_mm256_mask_cvtx2ps_ph(__m256h __W, __mmask16 __U, __m256 __A, __m256 __B) {
  return (__m256h)__builtin_ia32_vcvt2ps2phx256_mask(
      (__v8sf)__A, (__v8sf)__B, (__v16hf)__W, (__mmask16)__U);
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed
///    single-precision (32-bit) floating-point elements to a 256-bit vector
///    containing FP16 elements. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.fp16[i] := convert_fp32_to_fp16(__B.fp32[i])
/// 		ELSE
/// 			dst.fp16[i] := convert_fp32_to_fp16(__A.fp32[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.fp16[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PS2PHX instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [8 x float].
/// \param __B
///    A 256-bit vector of [8 x float].
/// \returns
///    A 256-bit vector of [16 x fp16]. Lower elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then zero is taken instead.
static __inline__ __m256h __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtx2ps_ph(__mmask16 __U, __m256 __A, __m256 __B) {
  return (__m256h)__builtin_ia32_vcvt2ps2phx256_mask(
      (__v8sf)__A, (__v8sf)__B, (__v16hf)_mm256_setzero_ph(), (__mmask16)__U);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.bf8[i] := convert_fp16_to_bf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    converted elements from \a __B using biases from \a __A; higher order
///    elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvtbiasph_bf8(__m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Merging mask \a __U is used to determine if
///    given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    converted elements from \a __B, using biases from \a __A; higher order
///    elements are zeroed. If corresponding mask bit is not set, then element
///    from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvtbiasph_bf8(__m128i __W, __mmask8 __U, __m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)(__m128i)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Zeroing mask \a __U is used to determine if
///    given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
///	 	dst.bf8[i] := convert_fp16_to_bf8_with_bias(__A.int8[2 * i], __B.fp16[i])
///	 ELSE
///	 	dst.bf8[i] := 0
///	 FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8 instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    converted elements from \a __B, using biases from \a __A; higher order
///    elements are zeroed. If corresponding mask bit is not set, then element
///    is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvtbiasph_bf8(__mmask8 __U, __m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)(__m128i)_mm_setzero_si128(),
      (__mmask8)__U);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.bf8[i] := convert_fp16_to_bf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Elements correspond to the
///    converted elements from \a __B using biases from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvtbiasph_bf8(__m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)_mm_undefined_si128(),
      (__mmask16)-1);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Merging mask \a __U is used to determine if
///    given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256 _mm256_mask_cvtbiasph_bf8(
    __m128i __W, __mmask16 __U, __m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)__W, (__mmask16)__U);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Zeroing mask \a __U is used to determine if
///    given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
///	 	dst.bf8[i] := convert_fp16_to_bf8_with_bias(__A.int8[2 * i], __B.fp16[i])
///	 ELSE
///	 	dst.bf8[i] := 0
///	 FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtbiasph_bf8(__mmask16 __U, __m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)_mm_setzero_si128(),
      (__mmask16)__U);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.bf8[i] := convert_fp16_to_bf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    converted elements from \a __B using biases from \a __A; higher order
///    elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_biasph_bf8(__m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8s_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated. Merging mask \a __U
///    is used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    converted elements from \a __B, using biases from \a __A; higher order
///    elements are zeroed. If corresponding mask bit is not set, then element
///    from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_mask_cvts_biasph_bf8(__m128i
		__W, __mmask8 __U, __m128i __A, __m128h __B) { return
	(__m128i)__builtin_ia32_vcvtbiasph2bf8s_128_mask( (__v16qi)__A,
			(__v8hf)__B, (__v16qi)(__m128i)__W, (__mmask8)__U); }

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated. Zeroing mask \a __U
///    is used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
///	 	dst.bf8[i] := convert_fp16_to_bf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
///	 ELSE
///	 	dst.bf8[i] := 0
///	 FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8S instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    converted elements from \a __B, using biases from \a __A; higher order
///    elements are zeroed. If corresponding mask bit is not set, then element
///    is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_biasph_bf8(__mmask8 __U, __m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8s_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)(__m128i)_mm_setzero_si128(),
      (__mmask8)__U);
}


/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.bf8[i] := convert_fp16_to_bf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Elements correspond to the
///    converted elements from \a __B using biases from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_biasph_bf8(__m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8s_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)_mm_undefined_si128(),
      (__mmask16)-1);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated. Merging mask \a __U
///    is used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256 _mm256_mask_cvts_biasph_bf8(
    __m128i __W, __mmask16 __U, __m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8s_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)__W, (__mmask16)__U);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E5M2 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated. Zeroing mask \a __U
///    is used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
///	 	dst.bf8[i] := convert_fp16_to_bf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
///	 ELSE
///	 	dst.bf8[i] := 0
///	 FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2BF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_biasph_bf8(__mmask16 __U, __m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2bf8s_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)_mm_setzero_si128(),
      (__mmask16)__U);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.hf8[i] := convert_fp16_to_hf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    converted elements from \a __B using biases from \a __A; higher order
///    elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvtbiasph_hf8(__m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Merging mask \a __U is used to determine if
///    given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    converted elements from \a __B, using biases from \a __A; higher order
///    elements are zeroed. If corresponding mask bit is not set, then element
///    from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvtbiasph_hf8(__m128i __W, __mmask8 __U, __m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)(__m128i)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Zeroing mask \a __U is used to determine if
///    given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
///	 	dst.hf8[i] := convert_fp16_to_hf8_with_bias(__A.int8[2 * i], __B.fp16[i])
///	 ELSE
///	 	dst.hf8[i] := 0
///	 FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8 instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    converted elements from \a __B, using biases from \a __A; higher order
///    elements are zeroed. If corresponding mask bit is not set, then element
///    is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvtbiasph_hf8(__mmask8 __U, __m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)(__m128i)_mm_setzero_si128(),
      (__mmask8)__U);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.hf8[i] := convert_fp16_to_hf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Elements correspond to the
///    converted elements from \a __B using biases from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvtbiasph_hf8(__m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)_mm_undefined_si128(),
      (__mmask16)-1);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Merging mask \a __U is used to determine if
///    given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8_with_bias(__A.int8[2 * i], __B.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256 _mm256_mask_cvtbiasph_hf8(
    __m128i __W, __mmask16 __U, __m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)__W, (__mmask16)__U);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Zeroing mask \a __U is used to determine if
///    given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
///	 	dst.hf8[i] := convert_fp16_to_hf8_with_bias(__A.int8[2 * i], __B.fp16[i])
///	 ELSE
///	 	dst.hf8[i] := 0
///	 FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtbiasph_hf8(__mmask16 __U, __m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)_mm_setzero_si128(),
      (__mmask16)__U);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.hf8[i] := convert_fp16_to_hf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    converted elements from \a __B using biases from \a __A; higher order
///    elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_biasph_hf8(__m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8s_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated. Merging mask \a __U
///    is used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    converted elements from \a __B, using biases from \a __A; higher order
///    elements are zeroed. If corresponding mask bit is not set, then element
///    from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_biasph_hf8(__m128i __W, __mmask8 __U, __m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8s_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)(__m128i)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated. Zeroing mask \a __U
///    is used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
///	 	dst.hf8[i] := convert_fp16_to_hf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
///	 ELSE
///	 	dst.hf8[i] := 0
///	 FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8S instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    converted elements from \a __B, using biases from \a __A; higher order
///    elements are zeroed. If corresponding mask bit is not set, then element
///    is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_biasph_hf8(__mmask8 __U, __m128i __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8s_128_mask(
      (__v16qi)__A, (__v8hf)__B, (__v16qi)(__m128i)_mm_setzero_si128(),
      (__mmask8)__U);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.hf8[i] := convert_fp16_to_hf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Elements correspond to the
///    converted elements from \a __B using biases from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_biasph_hf8(__m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8s_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)_mm_undefined_si128(),
      (__mmask16)-1);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated. Merging mask \a __U
///    is used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256 _mm256_mask_cvts_biasph_hf8(
    __m128i __W, __mmask16 __U, __m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8s_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)__W, (__mmask16)__U);
}

/// Convert 256-bit vector \a __B containing packed FP16 floating-point elements
///    to FP8 E4M3 numbers, using conversion biases stored in lower 8 bits of each
///    16-bit integer stored in \a __A. Results are saturated. Zeroing mask \a __U
///    is used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
///	 	dst.hf8[i] := convert_fp16_to_hf8_with_bias_saturate(__A.int8[2 * i], __B.fp16[i])
///	 ELSE
///	 	dst.hf8[i] := 0
///	 FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASPH2HF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Elements correspond to the converted
///    elements from \a __B, using biases from \a __A. If corresponding mask bit
///    is not set, then element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_biasph_hf8(__mmask16 __U, __m256i __A, __m256h __B) {
  return (__m128i)__builtin_ia32_vcvtbiasph2hf8s_256_mask(
      (__v32qi)__A, (__v16hf)__B, (__v16qi)(__m128i)_mm_setzero_si128(),
      (__mmask16)__U);
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF i < 8
/// 		dst.bf8[i] := convert_fp16_to_bf8(__B.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i - 8])
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvt2ph_bf8(__m128h __A,
                                                                  __m128h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2bf8_128((__v8hf)(__A),
                                                   (__v8hf)(__B));
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.bf8[i] := convert_fp16_to_bf8(__B.fp16[i])
/// 		ELSE
/// 			dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvt2ph_bf8(__m128i __W, __mmask16 __U, __m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      (__mmask16)__U, (__v16qi)_mm_cvt2ph_bf8(__A, __B), (__v16qi)__W);
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.bf8[i] := convert_fp16_to_bf8(__B.fp16[i])
/// 		ELSE
/// 			dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.bf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    zero is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvt2ph_bf8(__mmask16 __U, __m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      (__mmask16)__U, (__v16qi)_mm_cvt2ph_bf8(__A, __B),
      (__v16qi)(__m128i)_mm_setzero_si128());
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF i < 16
/// 		dst.bf8[i] := convert_fp16_to_bf8(__B.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i - 16])
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvt2ph_bf8(__m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_vcvt2ph2bf8_256((__v16hf)(__A),
                                                   (__v16hf)(__B));
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF __U[i]
/// 		IF i < 16
/// 			dst.bf8[i] := convert_fp16_to_bf8(__B.fp16[i])
/// 		ELSE
/// 			dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i - 16])
/// 		FI
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_mask_cvt2ph_bf8(
    __m256i __W, __mmask32 __U, __m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      (__mmask32)__U, (__v32qi)_mm256_cvt2ph_bf8(__A, __B), (__v32qi)__W);
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF __U[i]
/// 		IF i < 16
/// 			dst.bf8[i] := convert_fp16_to_bf8(__B.fp16[i])
/// 		ELSE
/// 			dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i - 16])
/// 		FI
/// 	ELSE
/// 		dst.bf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    zero is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvt2ph_bf8(__mmask32 __U, __m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      (__mmask32)__U, (__v32qi)_mm256_cvt2ph_bf8(__A, __B),
      (__v32qi)(__m256i)_mm256_setzero_si256());
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements.
///    Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF i < 8
/// 		dst.bf8[i] := convert_fp16_to_bf8_saturate(__B.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i - 8])
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_2ph_bf8(__m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2bf8s_128((__v8hf)(__A),
                                                    (__v8hf)(__B));
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.bf8[i] := convert_fp16_to_bf8_saturate(__B.fp16[i])
/// 		ELSE
/// 			dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_2ph_bf8(__m128i __W, __mmask16 __U, __m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      (__mmask16)__U, (__v16qi)_mm_cvts_2ph_bf8(__A, __B), (__v16qi)__W);
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.bf8[i] := convert_fp16_to_bf8_saturate(__B.fp16[i])
/// 		ELSE
/// 			dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.bf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    zero is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_2ph_bf8(__mmask16 __U, __m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      (__mmask16)__U, (__v16qi)_mm_cvts_2ph_bf8(__A, __B),
      (__v16qi)(__m128i)_mm_setzero_si128());
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements.
///    Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF i < 16
/// 		dst.bf8[i] := convert_fp16_to_bf8_saturate(__B.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i - 16])
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvts_2ph_bf8(__m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_vcvt2ph2bf8s_256((__v16hf)(__A),
                                                    (__v16hf)(__B));
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF __U[i]
/// 		IF i < 16
/// 			dst.bf8[i] := convert_fp16_to_bf8_saturate(__B.fp16[i])
/// 		ELSE
/// 			dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i - 16])
/// 		FI
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_mask_cvts_2ph_bf8(
    __m256i __W, __mmask32 __U, __m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      (__mmask32)__U, (__v32qi)_mm256_cvts_2ph_bf8(__A, __B), (__v32qi)__W);
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF __U[i]
/// 		IF i < 16
/// 			dst.bf8[i] := convert_fp16_to_bf8_saturate(__B.fp16[i])
/// 		ELSE
/// 			dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i - 16])
/// 		FI
/// 	ELSE
/// 		dst.bf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2BF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x bf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    zero is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_2ph_bf8(__mmask32 __U, __m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      (__mmask32)__U, (__v32qi)_mm256_cvts_2ph_bf8(__A, __B),
      (__v32qi)(__m256i)_mm256_setzero_si256());
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF i < 8
/// 		dst.hf8[i] := convert_fp16_to_hf8(__B.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i - 8])
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvt2ph_hf8(__m128h __A,
                                                                  __m128h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2hf8_128((__v8hf)(__A),
                                                   (__v8hf)(__B));
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.hf8[i] := convert_fp16_to_hf8(__B.fp16[i])
/// 		ELSE
/// 			dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvt2ph_hf8(__m128i __W, __mmask16 __U, __m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      (__mmask16)__U, (__v16qi)_mm_cvt2ph_hf8(__A, __B), (__v16qi)__W);
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.hf8[i] := convert_fp16_to_hf8(__B.fp16[i])
/// 		ELSE
/// 			dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.hf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    zero is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvt2ph_hf8(__mmask16 __U, __m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      (__mmask16)__U, (__v16qi)_mm_cvt2ph_hf8(__A, __B),
      (__v16qi)(__m128i)_mm_setzero_si128());
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF i < 16
/// 		dst.hf8[i] := convert_fp16_to_hf8(__B.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i - 16])
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvt2ph_hf8(__m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_vcvt2ph2hf8_256((__v16hf)(__A),
                                                   (__v16hf)(__B));
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF __U[i]
/// 		IF i < 16
/// 			dst.hf8[i] := convert_fp16_to_hf8(__B.fp16[i])
/// 		ELSE
/// 			dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i - 16])
/// 		FI
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_mask_cvt2ph_hf8(
    __m256i __W, __mmask32 __U, __m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      (__mmask32)__U, (__v32qi)_mm256_cvt2ph_hf8(__A, __B), (__v32qi)__W);
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF __U[i]
/// 		IF i < 16
/// 			dst.hf8[i] := convert_fp16_to_hf8(__B.fp16[i])
/// 		ELSE
/// 			dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i - 16])
/// 		FI
/// 	ELSE
/// 		dst.hf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    zero is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvt2ph_hf8(__mmask32 __U, __m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      (__mmask32)__U, (__v32qi)_mm256_cvt2ph_hf8(__A, __B),
      (__v32qi)(__m256i)_mm256_setzero_si256());
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements.
///    Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF i < 8
/// 		dst.hf8[i] := convert_fp16_to_hf8_saturate(__B.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i - 8])
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_2ph_hf8(__m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_vcvt2ph2hf8s_128((__v8hf)(__A),
                                                    (__v8hf)(__B));
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.hf8[i] := convert_fp16_to_hf8_saturate(__B.fp16[i])
/// 		ELSE
/// 			dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_2ph_hf8(__m128i __W, __mmask16 __U, __m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      (__mmask16)__U, (__v16qi)_mm_cvts_2ph_hf8(__A, __B), (__v16qi)__W);
}

/// Convert two 128-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		IF i < 8
/// 			dst.hf8[i] := convert_fp16_to_hf8_saturate(__B.fp16[i])
/// 		ELSE
/// 			dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i - 8])
/// 		FI
/// 	ELSE
/// 		dst.hf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \param __B
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower 8 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    zero is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_2ph_hf8(__mmask16 __U, __m128h __A, __m128h __B) {
  return (__m128i)__builtin_ia32_selectb_128(
      (__mmask16)__U, (__v16qi)_mm_cvts_2ph_hf8(__A, __B),
      (__v16qi)(__m128i)_mm_setzero_si128());
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements.
///    Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF i < 16
/// 		dst.hf8[i] := convert_fp16_to_hf8_saturate(__B.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i - 16])
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvts_2ph_hf8(__m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_vcvt2ph2hf8s_256((__v16hf)(__A),
                                                    (__v16hf)(__B));
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF __U[i]
/// 		IF i < 16
/// 			dst.hf8[i] := convert_fp16_to_hf8_saturate(__B.fp16[i])
/// 		ELSE
/// 			dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i - 16])
/// 		FI
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_mask_cvts_2ph_hf8(
    __m256i __W, __mmask32 __U, __m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      (__mmask32)__U, (__v32qi)_mm256_cvts_2ph_hf8(__A, __B), (__v32qi)__W);
}

/// Convert two 256-bit vectors, \a __A and \a __B, containing packed FP16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead. Resulting elements are saturated in case of overflow.
///
/// \code{.operation}
/// FOR i := 0 to 31
/// 	IF __U[i]
/// 		IF i < 16
/// 			dst.hf8[i] := convert_fp16_to_hf8_saturate(__B.fp16[i])
/// 		ELSE
/// 			dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i - 16])
/// 		FI
/// 	ELSE
/// 		dst.hf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2PH2HF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \param __B
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 256-bit vector of [32 x hf8]. Lower 16 elements correspond to the
///    (converted) elements from \a __B; higher order elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    zero is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_2ph_hf8(__mmask32 __U, __m256h __A, __m256h __B) {
  return (__m256i)__builtin_ia32_selectb_256(
      (__mmask32)__U, (__v32qi)_mm256_cvts_2ph_hf8(__A, __B),
      (__v32qi)(__m256i)_mm256_setzero_si256());
}

/// Convert 128-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 128-bit vector containing FP16 elements. The conversion is
///    exact.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.fp16[i] := convert_hf8_to_fp16(__A.hf8[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82PH instruction.
///
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 128-bit vector of [8 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128h __DEFAULT_FN_ATTRS128 _mm_cvthf8_ph(__m128i __A) {
  return (__m128h)__builtin_ia32_vcvthf8_2ph128_mask(
      (__v16qi)__A, (__v8hf)(__m128h)_mm_undefined_ph(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 128-bit vector containing FP16 elements. The conversion is
///    exact. Merging mask \a __U is used to determine if given element should be
///    taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.fp16[i] := convert_hf8_to_fp16(__A.hf8[i])
/// 	ELSE
/// 		dst.fp16[i] := __W.fp16[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82PH instruction.
///
/// \param __W
///    A 128-bit vector of [8 x fp16].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 128-bit vector of [8 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128h __DEFAULT_FN_ATTRS128
_mm_mask_cvthf8_ph(__m128h __W, __mmask8 __U, __m128i __A) {
  return (__m128h)__builtin_ia32_vcvthf8_2ph128_mask(
      (__v16qi)__A, (__v8hf)(__m128h)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 128-bit vector containing FP16 elements. The conversion is
///    exact. Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.fp16[i] := convert_hf8_to_fp16(__A.hf8[i])
/// 	ELSE
/// 		dst.fp16[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82PH instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 128-bit vector of [8 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    zero is taken instead.
static __inline__ __m128h __DEFAULT_FN_ATTRS128
_mm_maskz_cvthf8_ph(__mmask8 __U, __m128i __A) {
  return (__m128h)__builtin_ia32_vcvthf8_2ph128_mask(
      (__v16qi)__A, (__v8hf)(__m128h)_mm_setzero_ph(), (__mmask8)__U);
}

/// Convert 128-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 256-bit vector containing FP16 elements. The conversion is
///    exact.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.fp16[i] := convert_hf8_to_fp16(__A.hf8[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82PH instruction.
///
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 256-bit vector of [16 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256h __DEFAULT_FN_ATTRS256 _mm256_cvthf8_ph(__m128i __A) {
  return (__m256h)__builtin_ia32_vcvthf8_2ph256_mask(
      (__v16qi)__A, (__v16hf)(__m256h)_mm256_undefined_ph(), (__mmask16)-1);
}

/// Convert 128-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 256-bit vector containing FP16 elements. The conversion is
///    exact. Merging mask \a __U is used to determine if given element should be
///    taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.fp16[i] := convert_hf8_to_fp16(__A.hf8[i])
/// 	ELSE
/// 		dst.fp16[i] := __W.fp16[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82PH instruction.
///
/// \param __W
///    A 256-bit vector of [16 x fp16].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 256-bit vector of [16 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256h __DEFAULT_FN_ATTRS256
_mm256_mask_cvthf8_ph(__m256h __W, __mmask16 __U, __m128i __A) {
  return (__m256h)__builtin_ia32_vcvthf8_2ph256_mask(
      (__v16qi)__A, (__v16hf)(__m256h)__W, (__mmask16)__U);
}

/// Convert 128-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 256-bit vector containing FP16 elements. The conversion is
///    exact. Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.fp16[i] := convert_hf8_to_fp16(__A.hf8[i])
/// 	ELSE
/// 		dst.fp16[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82PH instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 256-bit vector of [16 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    zero is taken instead.
static __inline__ __m256h __DEFAULT_FN_ATTRS256
_mm256_maskz_cvthf8_ph(__mmask16 __U, __m128i __A) {
  return (__m256h)__builtin_ia32_vcvthf8_2ph256_mask(
      (__v16qi)__A, (__v16hf)(__m256h)_mm256_setzero_ph(), (__mmask16)__U);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Upper elements of
///    resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvtph_bf8(__m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Upper elements of
///    resulting vector are zeroed. Merging mask \a __U is used to determine if
///    given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If
///    corresponding mask bit is not set, then element from \a __W is taken
///    instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvtph_bf8(__m128i __W, __mmask8 __U, __m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Upper elements of
///    resulting vector are zeroed. Zeroing mask \a __U is used to determine if
///    given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8 instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If
///    corresponding mask bit is not set, then element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvtph_bf8(__mmask8 __U, __m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvtph_bf8(__m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask16)-1);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Merging mask \a __U is
///    used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvtph_bf8(__m128i __W, __mmask16 __U, __m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)__W, (__mmask16)__U);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Zeroing mask \a __U is
///    used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8(__A.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtph_bf8(__mmask16 __U, __m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask16)__U);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Upper elements of
///    resulting vector are zeroed. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvts_ph_bf8(__m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8s_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Upper elements of
///    resulting vector are zeroed. Results are saturated. Merging mask \a __U is
///    used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If
///    corresponding mask bit is not set, then element from \a __W is taken
///    instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_ph_bf8(__m128i __W, __mmask8 __U, __m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8s_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Upper elements of
///    resulting vector are zeroed. Results are saturated. Zeroing mask \a __U is
///    used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8S instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If
///    corresponding mask bit is not set, then element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_ph_bf8(__mmask8 __U, __m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8s_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_ph_bf8(__m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8s_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask16)-1);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Results are saturated.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := __W.bf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_ph_bf8(__m128i __W, __mmask16 __U, __m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8s_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)__W, (__mmask16)__U);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Results are saturated.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.bf8[i] := convert_fp16_to_bf8_saturate(__A.fp16[i])
/// 	ELSE
/// 		dst.bf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2BF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_ph_bf8(__mmask16 __U, __m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2bf8s_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask16)__U);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Upper elements of
///    resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvtph_hf8(__m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Upper elements of
///    resulting vector are zeroed. Merging mask \a __U is used to determine if
///    given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If
///    corresponding mask bit is not set, then element from \a __W is taken
///    instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvtph_hf8(__m128i __W, __mmask8 __U, __m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Upper elements of
///    resulting vector are zeroed. Zeroing mask \a __U is used to determine if
///    given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8 instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If
///    corresponding mask bit is not set, then element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvtph_hf8(__mmask8 __U, __m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvtph_hf8(__m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask16)-1);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Merging mask \a __U is
///    used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvtph_hf8(__m128i __W, __mmask16 __U, __m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)__W, (__mmask16)__U);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Zeroing mask \a __U is
///    used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8(__A.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtph_hf8(__mmask16 __U, __m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask16)__U);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Upper elements of
///    resulting vector are zeroed. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvts_ph_hf8(__m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8s_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Upper elements of
///    resulting vector are zeroed. Results are saturated. Merging mask \a __U is
///    used to determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If
///    corresponding mask bit is not set, then element from \a __W is taken
///    instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_ph_hf8(__m128i __W, __mmask8 __U, __m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8s_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Upper elements of
///    resulting vector are zeroed. Results are saturated. Zeroing mask \a __U is
///    used to determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8S instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If
///    corresponding mask bit is not set, then element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_ph_hf8(__mmask8 __U, __m128h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8s_128_mask(
      (__v8hf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Results are saturated.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_ph_hf8(__m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8s_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask16)-1);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Results are saturated.
///    Merging mask \a __U is used to determine if given element should be taken
///    from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := __W.hf8[i]
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_ph_hf8(__m128i __W, __mmask16 __U, __m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8s_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)__W, (__mmask16)__U);
}

/// Convert 256-bit vector \a __A containing packed FP16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Results are saturated.
///    Zeroing mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	IF __U[i]
/// 		dst.hf8[i] := convert_fp16_to_hf8_saturate(__A.fp16[i])
/// 	ELSE
/// 		dst.hf8[i] := 0
/// 	FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTPH2HF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x fp16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set,
///    then element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_ph_hf8(__mmask16 __U, __m256h __A) {
  return (__m128i)__builtin_ia32_vcvtph2hf8s_256_mask(
      (__v16hf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask16)__U);
}

// clang-format on

/* VNNI INT8 */
/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Merging
///    mask \a __U is used to determine if given element should be taken from
///    \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSD instruction.
///
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x char].
/// \param __B
///    A 128-bit vector of [16 x char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpbssd_epi32(__m128i __W, __mmask8 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbssd_epi32(__W, __A, __B), (__v4si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Zeroing
///    mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __A
///    A 128-bit vector of [16 x char].
/// \param __B
///    A 128-bit vector of [16 x char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpbssd_epi32(__mmask8 __U, __m128i __W, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbssd_epi32(__W, __A, __B),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Merging
///    mask \a __U is used to determine if given element should be taken from
///    \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSD instruction.
///
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x char].
/// \param __B
///    A 256-bit vector of [32 x char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpbssd_epi32(__m256i __W, __mmask8 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbssd_epi32(__W, __A, __B), (__v8si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Zeroing
///    mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __A
///    A 256-bit vector of [32 x char].
/// \param __B
///    A 256-bit vector of [32 x char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_dpbssd_epi32(__mmask8 __U, __m256i __W, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbssd_epi32(__W, __A, __B),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSDS instruction.
///
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x char].
/// \param __B
///    A 128-bit vector of [16 x char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpbssds_epi32(__m128i __W, __mmask8 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbssds_epi32(__W, __A, __B), (__v4si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __A
///    A 128-bit vector of [16 x char].
/// \param __B
///    A 128-bit vector of [16 x char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpbssds_epi32(__mmask8 __U, __m128i __W, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbssds_epi32(__W, __A, __B),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSDS instruction.
///
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x char].
/// \param __B
///    A 256-bit vector of [32 x char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpbssds_epi32(__m256i __W, __mmask8 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbssds_epi32(__W, __A, __B), (__v8si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding signed 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSSDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __A
///    A 256-bit vector of [32 x char].
/// \param __B
///    A 256-bit vector of [32 x char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_maskz_dpbssds_epi32(
    __mmask8 __U, __m256i __W, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbssds_epi32(__W, __A, __B),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Merging
///    mask \a __U is used to determine if given element should be taken from
///    \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUD instruction.
///
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x char].
/// \param __B
///    A 128-bit vector of [16 x unsigned char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpbsud_epi32(__m128i __W, __mmask8 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbsud_epi32(__W, __A, __B), (__v4si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Zeroing
///    mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __A
///    A 128-bit vector of [16 x char].
/// \param __B
///    A 128-bit vector of [16 x unsigned char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpbsud_epi32(__mmask8 __U, __m128i __W, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbsud_epi32(__W, __A, __B),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Merging
///    mask \a __U is used to determine if given element should be taken from
///    \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUD instruction.
///
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x char].
/// \param __B
///    A 256-bit vector of [32 x unsigned char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpbsud_epi32(__m256i __W, __mmask8 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbsud_epi32(__W, __A, __B), (__v8si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W, and store the packed 32-bit results in \a dst. Zeroing
///    mask \a __U is used to determine if given element should be zeroed
///    instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __A
///    A 256-bit vector of [32 x char].
/// \param __B
///    A 256-bit vector of [32 x unsigned char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_dpbsud_epi32(__mmask8 __U, __m256i __W, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbsud_epi32(__W, __A, __B),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUDS instruction.
///
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x char].
/// \param __B
///    A 128-bit vector of [16 x unsigned char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpbsuds_epi32(__m128i __W, __mmask8 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbsuds_epi32(__W, __A, __B), (__v4si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __A
///    A 128-bit vector of [16 x char].
/// \param __B
///    A 128-bit vector of [16 x unsigned char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpbsuds_epi32(__mmask8 __U, __m128i __W, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbsuds_epi32(__W, __A, __B),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUDS instruction.
///
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x char].
/// \param __B
///    A 256-bit vector of [32 x unsigned char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpbsuds_epi32(__m256i __W, __mmask8 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbsuds_epi32(__W, __A, __B), (__v8si)__W);
}

/// Multiply groups of 4 adjacent pairs of signed 8-bit integers in \a __A with
///    corresponding unsigned 8-bit integers in \a __B, producing 4 intermediate
///    signed 16-bit results. Sum these 4 results with the corresponding 32-bit
///    integer in \a __W with signed saturation, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBSUDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __A
///    A 256-bit vector of [32 x char].
/// \param __B
///    A 256-bit vector of [32 x unsigned char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_maskz_dpbsuds_epi32(
    __mmask8 __U, __m256i __W, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbsuds_epi32(__W, __A, __B),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUD instruction.
///
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x unsigned char].
/// \param __B
///    A 128-bit vector of [16 x unsigned char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpbuud_epi32(__m128i __W, __mmask8 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbuud_epi32(__W, __A, __B), (__v4si)__W);
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __A
///    A 128-bit vector of [16 x unsigned char].
/// \param __B
///    A 128-bit vector of [16 x unsigned char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpbuud_epi32(__mmask8 __U, __m128i __W, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbuud_epi32(__W, __A, __B),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUD instruction.
///
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x unsigned char].
/// \param __B
///    A 256-bit vector of [32 x unsigned char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpbuud_epi32(__m256i __W, __mmask8 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbuud_epi32(__W, __A, __B), (__v8si)__W);
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __A
///    A 256-bit vector of [32 x unsigned char].
/// \param __B
///    A 256-bit vector of [32 x unsigned char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_dpbuud_epi32(__mmask8 __U, __m256i __W, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbuud_epi32(__W, __A, __B),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUDS instruction.
///
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x unsigned char].
/// \param __B
///    A 128-bit vector of [16 x unsigned char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpbuuds_epi32(__m128i __W, __mmask8 __U, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbuuds_epi32(__W, __A, __B), (__v4si)__W);
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 128-bit vector of [4 x int].
/// \param __A
///    A 128-bit vector of [16 x unsigned char].
/// \param __B
///    A 128-bit vector of [16 x unsigned char].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpbuuds_epi32(__mmask8 __U, __m128i __W, __m128i __A, __m128i __B) {
  return (__m128i)__builtin_ia32_selectd_128(
      __U, (__v4si)_mm_dpbuuds_epi32(__W, __A, __B),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __W instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUDS instruction.
///
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x unsigned char].
/// \param __B
///    A 256-bit vector of [32 x unsigned char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpbuuds_epi32(__m256i __W, __mmask8 __U, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbuuds_epi32(__W, __A, __B), (__v8si)__W);
}

/// Multiply groups of 4 adjacent pairs of unsigned 8-bit integers in \a __A
///    with corresponding unsigned 8-bit integers in \a __B, producing 4
///    intermediate unsigned 16-bit results. Sum these 4 results with the
///    corresponding 32-bit integer in \a __W with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPBUUDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __W
///    A 256-bit vector of [8 x int].
/// \param __A
///    A 256-bit vector of [32 x unsigned char].
/// \param __B
///    A 256-bit vector of [32 x unsigned char].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_maskz_dpbuuds_epi32(
    __mmask8 __U, __m256i __W, __m256i __A, __m256i __B) {
  return (__m256i)__builtin_ia32_selectd_256(
      __U, (__v8si)_mm256_dpbuuds_epi32(__W, __A, __B),
      (__v8si)_mm256_setzero_si256());
}

/* VNNI INT16 */
/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUD instruction.
///
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 128-bit vector of [8 x short].
/// \param __C
///    A 128-bit vector of [8 x unsigned short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpwsud_epi32(__m128i __A, __mmask8 __U, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwsud_epi32(__A, __B, __C), (__v4si)__A);
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __B
///    A 128-bit vector of [8 x short].
/// \param __C
///    A 128-bit vector of [8 x unsigned short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpwsud_epi32(__mmask8 __U, __m128i __A, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwsud_epi32(__A, __B, __C),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUD instruction.
///
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 256-bit vector of [16 x short].
/// \param __C
///    A 256-bit vector of [16 x unsigned short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpwsud_epi32(__m256i __A, __mmask8 __U, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwsud_epi32(__A, __B, __C), (__v8si)__A);
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __B
///    A 256-bit vector of [16 x short].
/// \param __C
///    A 256-bit vector of [16 x unsigned short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_dpwsud_epi32(__mmask8 __U, __m256i __A, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwsud_epi32(__A, __B, __C),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUDS instruction.
///
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 128-bit vector of [8 x short].
/// \param __C
///    A 128-bit vector of [8 x unsigned short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpwsuds_epi32(__m128i __A, __mmask8 __U, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwsuds_epi32(__A, __B, __C), (__v4si)__A);
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __B
///    A 128-bit vector of [8 x short].
/// \param __C
///    A 128-bit vector of [8 x unsigned short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpwsuds_epi32(__mmask8 __U, __m128i __A, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwsuds_epi32(__A, __B, __C),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUDS instruction.
///
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 256-bit vector of [16 x short].
/// \param __C
///    A 256-bit vector of [16 x unsigned short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpwsuds_epi32(__m256i __A, __mmask8 __U, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwsuds_epi32(__A, __B, __C), (__v8si)__A);
}

/// Multiply groups of 2 adjacent pairs of signed 16-bit integers in \a __B with
///    corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWSUDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __B
///    A 256-bit vector of [16 x short].
/// \param __C
///    A 256-bit vector of [16 x unsigned short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_maskz_dpwsuds_epi32(
    __mmask8 __U, __m256i __A, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwsuds_epi32(__A, __B, __C),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSD instruction.
///
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 128-bit vector of [8 x unsigned short].
/// \param __C
///    A 128-bit vector of [8 x short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpwusd_epi32(__m128i __A, __mmask8 __U, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwusd_epi32(__A, __B, __C), (__v4si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __B
///    A 128-bit vector of [8 x unsigned short].
/// \param __C
///    A 128-bit vector of [8 x short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpwusd_epi32(__mmask8 __U, __m128i __A, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwusd_epi32(__A, __B, __C),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSD instruction.
///
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 256-bit vector of [16 x unsigned short].
/// \param __C
///    A 256-bit vector of [16 x short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpwusd_epi32(__m256i __A, __mmask8 __U, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwusd_epi32(__A, __B, __C), (__v8si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __B
///    A 256-bit vector of [16 x unsigned short].
/// \param __C
///    A 256-bit vector of [16 x short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_dpwusd_epi32(__mmask8 __U, __m256i __A, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwusd_epi32(__A, __B, __C),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSDS instruction.
///
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 128-bit vector of [8 x unsigned short].
/// \param __C
///    A 128-bit vector of [8 x short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpwusds_epi32(__m128i __A, __mmask8 __U, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwusds_epi32(__A, __B, __C), (__v4si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __B
///    A 128-bit vector of [8 x unsigned short].
/// \param __C
///    A 128-bit vector of [8 x short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpwusds_epi32(__mmask8 __U, __m128i __A, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwusds_epi32(__A, __B, __C),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSDS instruction.
///
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 256-bit vector of [16 x unsigned short].
/// \param __C
///    A 256-bit vector of [16 x short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpwusds_epi32(__m256i __A, __mmask8 __U, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwusds_epi32(__A, __B, __C), (__v8si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding signed 16-bit integers in \a __C, producing 2
///    intermediate signed 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with signed saturation, and store
///    the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUSDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __B
///    A 256-bit vector of [16 x unsigned short].
/// \param __C
///    A 256-bit vector of [16 x short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_maskz_dpwusds_epi32(
    __mmask8 __U, __m256i __A, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwusds_epi32(__A, __B, __C),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUD instruction.
///
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 128-bit vector of [8 x unsigned short].
/// \param __C
///    A 128-bit vector of [8 x unsigned short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpwuud_epi32(__m128i __A, __mmask8 __U, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwuud_epi32(__A, __B, __C), (__v4si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __B
///    A 128-bit vector of [8 x unsigned short].
/// \param __C
///    A 128-bit vector of [8 x unsigned short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpwuud_epi32(__mmask8 __U, __m128i __A, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwuud_epi32(__A, __B, __C),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Merging mask \a __U is used to determine if given
///    element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUD instruction.
///
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 256-bit vector of [16 x unsigned short].
/// \param __C
///    A 256-bit vector of [16 x unsigned short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpwuud_epi32(__m256i __A, __mmask8 __U, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwuud_epi32(__A, __B, __C), (__v8si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A, and store the packed 32-bit
///    results in \a dst. Zeroing mask \a __U is used to determine if given
///    element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUD instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __B
///    A 256-bit vector of [16 x unsigned short].
/// \param __C
///    A 256-bit vector of [16 x unsigned short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_dpwuud_epi32(__mmask8 __U, __m256i __A, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwuud_epi32(__A, __B, __C),
      (__v8si)_mm256_setzero_si256());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUDS instruction.
///
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 128-bit vector of [8 x unsigned short].
/// \param __C
///    A 128-bit vector of [8 x unsigned short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_dpwuuds_epi32(__m128i __A, __mmask8 __U, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwuuds_epi32(__A, __B, __C), (__v4si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 3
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
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [4 x int].
/// \param __B
///    A 128-bit vector of [8 x unsigned short].
/// \param __C
///    A 128-bit vector of [8 x unsigned short].
/// \returns
///    A 128-bit vector of [4 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_dpwuuds_epi32(__mmask8 __U, __m128i __A, __m128i __B, __m128i __C) {
  return (__m128i)__builtin_ia32_selectd_128(
      (__mmask8)__U, (__v4si)_mm_dpwuuds_epi32(__A, __B, __C),
      (__v4si)_mm_setzero_si128());
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Merging mask \a __U is used to
///    determine if given element should be taken from \a __A instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUDS instruction.
///
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __U
///    An 8-bit merging mask.
/// \param __B
///    A 256-bit vector of [16 x unsigned short].
/// \param __C
///    A 256-bit vector of [16 x unsigned short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element from \a __A is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_dpwuuds_epi32(__m256i __A, __mmask8 __U, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwuuds_epi32(__A, __B, __C), (__v8si)__A);
}

/// Multiply groups of 2 adjacent pairs of unsigned 16-bit integers in \a __B
///    with corresponding unsigned 16-bit integers in \a __C, producing 2
///    intermediate unsigned 32-bit results. Sum these 2 results with the
///    corresponding 32-bit integer in \a __A with unsigned saturation, and
///    store the packed 32-bit results in \a dst. Zeroing mask \a __U is used to
///    determine if given element should be zeroed instead.
///
/// \code{.operation}
/// FOR j := 0 to 7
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
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VPDPWUUDS instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [8 x int].
/// \param __B
///    A 256-bit vector of [16 x unsigned short].
/// \param __C
///    A 256-bit vector of [16 x unsigned short].
/// \returns
///    A 256-bit vector of [8 x int]. If corresponding mask bit is not set, then
///    element is zeroed instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256 _mm256_maskz_dpwuuds_epi32(
    __mmask8 __U, __m256i __A, __m256i __B, __m256i __C) {
  return (__m256i)__builtin_ia32_selectd_256(
      (__mmask8)__U, (__v8si)_mm256_dpwuuds_epi32(__A, __B, __C),
      (__v8si)_mm256_setzero_si256());
}

#undef __DEFAULT_FN_ATTRS128
#undef __DEFAULT_FN_ATTRS256

#endif // __AVX10V1AUXINTRIN_H
#endif // __SSE2__
