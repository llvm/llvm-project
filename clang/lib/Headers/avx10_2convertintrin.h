/*===--------------- avx10_2convertintrin.h - AVX10_2CONVERT ---------------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===-----------------------------------------------------------------------===
 */
#ifndef __IMMINTRIN_H
#error                                                                         \
    "Never use <avx10_2convertintrin.h> directly; include <immintrin.h> instead."
#endif // __IMMINTRIN_H

#ifdef __SSE2__

#ifndef __AVX10_2CONVERTINTRIN_H
#define __AVX10_2CONVERTINTRIN_H

/* Define the default attributes for the functions in this file. */
#define __DEFAULT_FN_ATTRS128                                                  \
  __attribute__((__always_inline__, __nodebug__, __target__("avx10.2"),        \
                 __min_vector_width__(128)))
#define __DEFAULT_FN_ATTRS256                                                  \
  __attribute__((__always_inline__, __nodebug__, __target__("avx10.2"),        \
                 __min_vector_width__(256)))

/// Convert 128-bit vector \a __A, containing packed FP8 E5M2 floating-point
///    elements to a 128-bit vector containing FP16 elements. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	dst.fp16[i] := convert_bf8_to_fp16(__A.bf8[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic does not correspond to a single instruction.
///
/// \param __A
///    A 128-bit vector of [16 x bf8].
/// \returns
///    A 128-bit vector of [8 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m128h __DEFAULT_FN_ATTRS128 _mm_cvtbf8_ph(__m128i __A) {
  return _mm_castsi128_ph(_mm_slli_epi16(_mm_cvtepi8_epi16(__A), 8));
}

/// Convert 128-bit vector \a __A, containing packed FP8 E5M2 floating-point
///    elements to a 128-bit vector containing FP16 elements. The conversion is
///    exact. Merging mask \a __U is used to determine if given element should be
///    taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.fp16[i] := convert_bf8_to_fp16(__A.bf8[i])
/// 	ELSE
/// 		dst.fp16[i] := __W.fp16[i]
/// 	FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic does not correspond to a single instruction.
///
/// \param __W
///    A 128-bit vector of [8 x fp16].
/// \param __U
///    A 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x bf8].
/// \returns
///    A 128-bit vector of [8 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m128h __DEFAULT_FN_ATTRS128
_mm_mask_cvtbf8_ph(__m128h __W, __mmask8 __U, __m128i __A) {
  return _mm_castsi128_ph(
      _mm_mask_slli_epi16((__m128i)__W, __U, _mm_cvtepi8_epi16(__A), 8));
}

/// Convert 128-bit vector \a __A, containing packed FP8 E5M2 floating-point
///    elements to a 128-bit vector containing FP16 elements. The conversion is
///    exact. Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 7
/// 	IF __U[i]
/// 		dst.fp16[i] := convert_bf8_to_fp16(__A.bf8[i])
/// 	ELSE
/// 		dst.fp16[i] := 0
/// 	FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic does not correspond to a single instruction.
///
/// \param __U
///    A 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [16 x bf8].
/// \returns
///    A 128-bit vector of [8 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    zero is taken instead.
static __inline__ __m128h __DEFAULT_FN_ATTRS128
_mm_maskz_cvtbf8_ph(__mmask8 __U, __m128i __A) {
  return _mm_castsi128_ph(_mm_slli_epi16(_mm_maskz_cvtepi8_epi16(__U, __A), 8));
}

/// Convert 256-bit vector \a __A, containing packed FP8 E4M3 floating-point
///    elements to a 256-bit vector containing FP16 elements. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 to 15
/// 	dst.fp16[i] := convert_bf8_to_fp16(__A.bf8[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic does not correspond to a single instruction.
///
/// \param __A
///    A 256-bit vector of [32 x bf8].
/// \returns
///    A 256-bit vector of [16 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A.
static __inline__ __m256h __DEFAULT_FN_ATTRS256 _mm256_cvtbf8_ph(__m128i __A) {
  return _mm256_castsi256_ph(_mm256_slli_epi16(_mm256_cvtepi8_epi16(__A), 8));
}

/// Convert 256-bit vector \a __A, containing packed FP8 E5M2 floating-point
///    elements to a 256-bit vector containing FP16 elements. The conversion is
///    exact. Merging mask \a __U is used to determine if given element should be
///    taken from \a __W instead.
///
/// \code{.operation}
/// FOR i := 0 to 15 
/// 	IF __U[i]
/// 		dst.fp16[i] := convert_bf8_to_fp16(__A.bf8[i])
/// 	ELSE
/// 		dst.fp16[i] := __W.fp16[i]
/// 	FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic does not correspond to a single instruction.
///
/// \param __W
///    A 256-bit vector of [16 x fp16].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x bf8].
/// \returns
///    A 256-bit vector of [16 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    element from \a __W is taken instead.
static __inline__ __m256h __DEFAULT_FN_ATTRS256
_mm256_mask_cvtbf8_ph(__m256h __W, __mmask16 __U, __m128i __A) {
  return _mm256_castsi256_ph(
      _mm256_mask_slli_epi16((__m256i)__W, __U, _mm256_cvtepi8_epi16(__A), 8));
}

/// Convert 256-bit vector \a __A, containing packed FP8 E5M2 floating-point
///    elements to a 256-bit vector containing FP16 elements. The conversion is
///    exact. Zeroing mask \a __U is used to determine if given element should be
///    zeroed instead.
///
/// \code{.operation}
/// FOR i := 0 to 15 
/// 	IF __U[i]
/// 		dst.fp16[i] := convert_bf8_to_fp16(__A.bf8[i])
/// 	ELSE
/// 		dst.fp16[i] := 0
/// 	FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic does not correspond to a single instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [32 x bf8].
/// \returns
///    A 256-bit vector of [16 x fp16]. Resulting elements correspond to the
///    (converted) elements from \a __A. If corresponding mask bit is not set, then
///    zero is taken instead.
static __inline__ __m256h __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtbf8_ph(__mmask16 __U, __m128i __A) {
  return _mm256_castsi256_ph(
      _mm256_slli_epi16(_mm256_maskz_cvtepi8_epi16(__U, __A), 8));
}

#undef __DEFAULT_FN_ATTRS128
#undef __DEFAULT_FN_ATTRS256

#endif // __AVX10_2CONVERTINTRIN_H
#endif // __SSE2__
