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

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements. Upper elements of the
///    resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvtbf16_bf8(__m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf8_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements,
///    merging with \a __W per \a __U. Upper elements of the resulting vector
///    are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvtbf16_bf8(__m128i __W, __mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf8_128_mask(
      (__v8bf)__A, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements,
///    zero-masked by \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8 instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvtbf16_bf8(__mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf8_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvtbf16_bf8(__m256bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf8_256((__v16bf)__A);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvtbf16_bf8(__m128i __W, __mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162bf8_256((__v16bf)__A),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtbf16_bf8(__mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162bf8_256((__v16bf)__A),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvtbf16_bf8(__m512bh __A) {
  return (__m256i)__builtin_ia32_vcvtbf162bf8_512((__v32bf)__A);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvtbf16_bf8(__m256i __W, __mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162bf8_512((__v32bf)__A),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtbf16_bf8(__mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162bf8_512((__v32bf)__A),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation. Upper
///    elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_bf16_bf8(__m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf8s_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation,
///    merging with \a __W per \a __U. Upper elements of the resulting vector
///    are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_bf16_bf8(__m128i __W, __mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf8s_128_mask(
      (__v8bf)__A, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation,
///    zero-masked by \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8S instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_bf16_bf8(__mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf8s_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_bf16_bf8(__m256bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162bf8s_256((__v16bf)__A);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_bf16_bf8(__m128i __W, __mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162bf8s_256((__v16bf)__A),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_bf16_bf8(__mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162bf8s_256((__v16bf)__A),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_bf16_bf8(__m512bh __A) {
  return (__m256i)__builtin_ia32_vcvtbf162bf8s_512((__v32bf)__A);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements with saturation,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_bf16_bf8(__m256i __W, __mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162bf8s_512((__v32bf)__A),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements with saturation,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162BF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_bf16_bf8(__mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162bf8s_512((__v32bf)__A),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements. Upper elements of the
///    resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvtbf16_hf8(__m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162hf8_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements,
///    merging with \a __W per \a __U. Upper elements of the resulting vector
///    are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvtbf16_hf8(__m128i __W, __mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162hf8_128_mask(
      (__v8bf)__A, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements,
///    zero-masked by \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8 instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvtbf16_hf8(__mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162hf8_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvtbf16_hf8(__m256bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162hf8_256((__v16bf)__A);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvtbf16_hf8(__m128i __W, __mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162hf8_256((__v16bf)__A),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtbf16_hf8(__mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162hf8_256((__v16bf)__A),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvtbf16_hf8(__m512bh __A) {
  return (__m256i)__builtin_ia32_vcvtbf162hf8_512((__v32bf)__A);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvtbf16_hf8(__m256i __W, __mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162hf8_512((__v32bf)__A),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtbf16_hf8(__mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162hf8_512((__v32bf)__A),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation. Upper
///    elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_bf16_hf8(__m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162hf8s_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation,
///    merging with \a __W per \a __U. Upper elements of the resulting vector
///    are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_bf16_hf8(__m128i __W, __mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162hf8s_128_mask(
      (__v8bf)__A, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation,
///    zero-masked by \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8S instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_bf16_hf8(__mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162hf8s_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_bf16_hf8(__m256bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162hf8s_256((__v16bf)__A);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_bf16_hf8(__m128i __W, __mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162hf8s_256((__v16bf)__A),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_bf16_hf8(__mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162hf8s_256((__v16bf)__A),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_bf16_hf8(__m512bh __A) {
  return (__m256i)__builtin_ia32_vcvtbf162hf8s_512((__v32bf)__A);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements with saturation,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_bf16_hf8(__m256i __W, __mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162hf8s_512((__v32bf)__A),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements with saturation,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162HF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_bf16_hf8(__mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162hf8s_512((__v32bf)__A),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements. Upper elements of the
///    resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvtbf16_uf8(__m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uf8_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements,
///    merging with \a __W per \a __U. Upper elements of the resulting vector
///    are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x uf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvtbf16_uf8(__m128i __W, __mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uf8_128_mask(
      (__v8bf)__A, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements,
///    zero-masked by \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8 instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvtbf16_uf8(__mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uf8_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvtbf16_uf8(__m256bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uf8_256((__v16bf)__A);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x uf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvtbf16_uf8(__m128i __W, __mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162uf8_256((__v16bf)__A),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtbf16_uf8(__mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162uf8_256((__v16bf)__A),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing UE5M3 FP8 elements.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvtbf16_uf8(__m512bh __A) {
  return (__m256i)__builtin_ia32_vcvtbf162uf8_512((__v32bf)__A);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing UE5M3 FP8 elements,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x uf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvtbf16_uf8(__m256i __W, __mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162uf8_512((__v32bf)__A),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing UE5M3 FP8 elements,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtbf16_uf8(__mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162uf8_512((__v32bf)__A),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements with saturation. Upper
///    elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_bf16_uf8(__m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uf8s_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements with saturation,
///    merging with \a __W per \a __U. Upper elements of the resulting vector
///    are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x uf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_bf16_uf8(__m128i __W, __mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uf8s_128_mask(
      (__v8bf)__A, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements with saturation,
///    zero-masked by \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8S instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8]. Lower elements correspond to the
///    (converted) elements from \a __A; upper elements are zeroed. If the
///    corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_bf16_uf8(__mmask8 __U, __m128bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uf8s_128_mask(
      (__v8bf)__A, (__v16qi)(__m128i)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_bf16_uf8(__m256bh __A) {
  return (__m128i)__builtin_ia32_vcvtbf162uf8s_256((__v16bf)__A);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements with saturation,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x uf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_bf16_uf8(__m128i __W, __mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162uf8s_256((__v16bf)__A),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __A containing packed BF16 floating-point elements
///    to a 128-bit vector containing UE5M3 FP8 elements with saturation,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_bf16_uf8(__mmask16 __U, __m256bh __A) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbf162uf8s_256((__v16bf)__A),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing UE5M3 FP8 elements with saturation.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_bf16_uf8(__m512bh __A) {
  return (__m256i)__builtin_ia32_vcvtbf162uf8s_512((__v32bf)__A);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing UE5M3 FP8 elements with saturation,
///    merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x uf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_bf16_uf8(__m256i __W, __mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162uf8s_512((__v32bf)__A),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __A containing packed BF16 floating-point elements
///    to a 256-bit vector containing UE5M3 FP8 elements with saturation,
///    zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i])
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF162UF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from \a __A.
///    If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_bf16_uf8(__mmask32 __U, __m512bh __A) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbf162uf8s_512((__v32bf)__A),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements.
///    Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.bf8[i] := convert_bf16_to_bf8(__B.bf16[i])
///   ELSE
///     dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvt2bf16_bf8(__m128bh __A,
                                                                 __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162bf8_128((__v8bf)__A, (__v8bf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements,
///    merge-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.bf8[i] := convert_bf16_to_bf8(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvt2bf16_bf8(__m128i __W, __mmask16 __U, __m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162bf8_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)__W);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements,
///    zero-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.bf8[i] := convert_bf16_to_bf8(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvt2bf16_bf8(__mmask16 __U, __m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162bf8_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements.
///    Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.bf8[i] := convert_bf16_to_bf8(__B.bf16[i])
///   ELSE
///     dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvt2bf16_bf8(__m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_vcvt2bf162bf8_256((__v16bf)__A, (__v16bf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements,
///    merge-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.bf8[i] := convert_bf16_to_bf8(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i - 16])
///     FI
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
/// This intrinsic corresponds to the \c VCVT2BF162BF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_cvt2bf16_bf8(__m256i __W, __mmask32 __U, __m256bh __A,
                         __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162bf8_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)__W);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements,
///    zero-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.bf8[i] := convert_bf16_to_bf8(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i - 16])
///     FI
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
/// This intrinsic corresponds to the \c VCVT2BF162BF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvt2bf16_bf8(__mmask32 __U, __m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162bf8_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements.
///    Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.bf8[i] := convert_bf16_to_bf8(__B.bf16[i])
///   ELSE
///     dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i - 32])
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_cvt2bf16_bf8(__m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_vcvt2bf162bf8_512((__v32bf)__A, (__v32bf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements,
///    merge-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.bf8[i] := convert_bf16_to_bf8(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8 instruction.
///
/// \param __W
///    A 512-bit vector of [64 x bf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvt2bf16_bf8(__m512i __W, __mmask64 __U, __m512bh __A,
                         __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162bf8_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)__W);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements,
///    zero-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.bf8[i] := convert_bf16_to_bf8(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8 instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvt2bf16_bf8(__mmask64 __U, __m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162bf8_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)_mm512_setzero_si512());
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements
///    with saturation. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__B.bf16[i])
///   ELSE
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_2bf16_bf8(__m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162bf8s_128((__v8bf)__A, (__v8bf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements
///    with saturation, merge-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_2bf16_bf8(__m128i __W, __mmask16 __U, __m128bh __A,
                        __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162bf8s_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)__W);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E5M2 FP8 elements
///    with saturation, zero-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_2bf16_bf8(__mmask16 __U, __m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162bf8s_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements
///    with saturation. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__B.bf16[i])
///   ELSE
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvts_2bf16_bf8(__m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_vcvt2bf162bf8s_256((__v16bf)__A, (__v16bf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements
///    with saturation, merge-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i - 16])
///     FI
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
/// This intrinsic corresponds to the \c VCVT2BF162BF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_2bf16_bf8(__m256i __W, __mmask32 __U, __m256bh __A,
                         __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162bf8s_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)__W);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E5M2 FP8 elements
///    with saturation, zero-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i - 16])
///     FI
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
/// This intrinsic corresponds to the \c VCVT2BF162BF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_2bf16_bf8(__mmask32 __U, __m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162bf8s_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements
///    with saturation. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__B.bf16[i])
///   ELSE
///     dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i - 32])
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_cvts_2bf16_bf8(__m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_vcvt2bf162bf8s_512((__v32bf)__A, (__v32bf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements
///    with saturation, merge-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8S instruction.
///
/// \param __W
///    A 512-bit vector of [64 x bf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_2bf16_bf8(__m512i __W, __mmask64 __U, __m512bh __A,
                         __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162bf8s_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)__W);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E5M2 FP8 elements
///    with saturation, zero-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__B.bf16[i])
///     ELSE
///       dst.bf8[i] := convert_bf16_to_bf8_saturate(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162BF8S instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x bf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_2bf16_bf8(__mmask64 __U, __m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162bf8s_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)_mm512_setzero_si512());
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements.
///    Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.hf8[i] := convert_bf16_to_hf8(__B.bf16[i])
///   ELSE
///     dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvt2bf16_hf8(__m128bh __A,
                                                                 __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162hf8_128((__v8bf)__A, (__v8bf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements,
///    merge-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.hf8[i] := convert_bf16_to_hf8(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvt2bf16_hf8(__m128i __W, __mmask16 __U, __m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162hf8_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)__W);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements,
///    zero-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.hf8[i] := convert_bf16_to_hf8(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvt2bf16_hf8(__mmask16 __U, __m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162hf8_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements.
///    Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.hf8[i] := convert_bf16_to_hf8(__B.bf16[i])
///   ELSE
///     dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvt2bf16_hf8(__m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_vcvt2bf162hf8_256((__v16bf)__A, (__v16bf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements,
///    merge-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.hf8[i] := convert_bf16_to_hf8(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i - 16])
///     FI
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
/// This intrinsic corresponds to the \c VCVT2BF162HF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_cvt2bf16_hf8(__m256i __W, __mmask32 __U, __m256bh __A,
                         __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162hf8_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)__W);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements,
///    zero-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.hf8[i] := convert_bf16_to_hf8(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i - 16])
///     FI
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
/// This intrinsic corresponds to the \c VCVT2BF162HF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvt2bf16_hf8(__mmask32 __U, __m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162hf8_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements.
///    Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.hf8[i] := convert_bf16_to_hf8(__B.bf16[i])
///   ELSE
///     dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i - 32])
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_cvt2bf16_hf8(__m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_vcvt2bf162hf8_512((__v32bf)__A, (__v32bf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements,
///    merge-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.hf8[i] := convert_bf16_to_hf8(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8 instruction.
///
/// \param __W
///    A 512-bit vector of [64 x hf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvt2bf16_hf8(__m512i __W, __mmask64 __U, __m512bh __A,
                         __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162hf8_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)__W);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements,
///    zero-masked by \a __U. Lower half comes from \a __B, upper half from
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.hf8[i] := convert_bf16_to_hf8(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8 instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvt2bf16_hf8(__mmask64 __U, __m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162hf8_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)_mm512_setzero_si512());
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements
///    with saturation. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__B.bf16[i])
///   ELSE
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_2bf16_hf8(__m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162hf8s_128((__v8bf)__A, (__v8bf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements
///    with saturation, merge-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_2bf16_hf8(__m128i __W, __mmask16 __U, __m128bh __A,
                        __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162hf8s_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)__W);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing E4M3 FP8 elements
///    with saturation, zero-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_2bf16_hf8(__mmask16 __U, __m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162hf8s_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements
///    with saturation. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__B.bf16[i])
///   ELSE
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvts_2bf16_hf8(__m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_vcvt2bf162hf8s_256((__v16bf)__A, (__v16bf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements
///    with saturation, merge-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i - 16])
///     FI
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
/// This intrinsic corresponds to the \c VCVT2BF162HF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_2bf16_hf8(__m256i __W, __mmask32 __U, __m256bh __A,
                         __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162hf8s_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)__W);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing E4M3 FP8 elements
///    with saturation, zero-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i - 16])
///     FI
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
/// This intrinsic corresponds to the \c VCVT2BF162HF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_2bf16_hf8(__mmask32 __U, __m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162hf8s_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements
///    with saturation. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__B.bf16[i])
///   ELSE
///     dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i - 32])
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_cvts_2bf16_hf8(__m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_vcvt2bf162hf8s_512((__v32bf)__A, (__v32bf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements
///    with saturation, merge-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8S instruction.
///
/// \param __W
///    A 512-bit vector of [64 x hf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_2bf16_hf8(__m512i __W, __mmask64 __U, __m512bh __A,
                         __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162hf8s_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)__W);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing E4M3 FP8 elements
///    with saturation, zero-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__B.bf16[i])
///     ELSE
///       dst.hf8[i] := convert_bf16_to_hf8_saturate(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162HF8S instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x hf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_2bf16_hf8(__mmask64 __U, __m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162hf8s_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)_mm512_setzero_si512());
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing UE5M3 FP8
///    elements. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.uf8[i] := convert_bf16_to_uf8(__B.bf16[i])
///   ELSE
///     dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m128i __DEFAULT_FN_ATTRS128 _mm_cvt2bf16_uf8(__m128bh __A,
                                                                 __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162uf8_128((__v8bf)__A, (__v8bf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing UE5M3 FP8
///    elements, merge-masked by \a __U. Lower half comes from \a __B, upper
///    half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.uf8[i] := convert_bf16_to_uf8(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x uf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvt2bf16_uf8(__m128i __W, __mmask16 __U, __m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162uf8_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)__W);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing UE5M3 FP8
///    elements, zero-masked by \a __U. Lower half comes from \a __B, upper half
///    from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.uf8[i] := convert_bf16_to_uf8(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvt2bf16_uf8(__mmask16 __U, __m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162uf8_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing UE5M3 FP8
///    elements. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.uf8[i] := convert_bf16_to_uf8(__B.bf16[i])
///   ELSE
///     dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvt2bf16_uf8(__m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_vcvt2bf162uf8_256((__v16bf)__A, (__v16bf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing UE5M3 FP8
///    elements, merge-masked by \a __U. Lower half comes from \a __B, upper
///    half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.uf8[i] := convert_bf16_to_uf8(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i - 16])
///     FI
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x uf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_cvt2bf16_uf8(__m256i __W, __mmask32 __U, __m256bh __A,
                         __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162uf8_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)__W);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing UE5M3 FP8
///    elements, zero-masked by \a __U. Lower half comes from \a __B, upper half
///    from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.uf8[i] := convert_bf16_to_uf8(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i - 16])
///     FI
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvt2bf16_uf8(__mmask32 __U, __m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162uf8_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing UE5M3 FP8
///    elements. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.uf8[i] := convert_bf16_to_uf8(__B.bf16[i])
///   ELSE
///     dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i - 32])
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_cvt2bf16_uf8(__m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_vcvt2bf162uf8_512((__v32bf)__A, (__v32bf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing UE5M3 FP8
///    elements, merge-masked by \a __U. Lower half comes from \a __B, upper
///    half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.uf8[i] := convert_bf16_to_uf8(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8 instruction.
///
/// \param __W
///    A 512-bit vector of [64 x uf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvt2bf16_uf8(__m512i __W, __mmask64 __U, __m512bh __A,
                         __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162uf8_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)__W);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing UE5M3 FP8
///    elements, zero-masked by \a __U. Lower half comes from \a __B, upper half
///    from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.uf8[i] := convert_bf16_to_uf8(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8 instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvt2bf16_uf8(__mmask64 __U, __m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162uf8_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)_mm512_setzero_si512());
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing UE5M3 FP8 elements
///    with saturation. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF i < 8
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__B.bf16[i])
///   ELSE
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i - 8])
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_2bf16_uf8(__m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvt2bf162uf8s_128((__v8bf)__A, (__v8bf)__B);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing UE5M3 FP8 elements
///    with saturation, merge-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x uf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_2bf16_uf8(__m128i __W, __mmask16 __U, __m128bh __A,
                        __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162uf8s_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)__W);
}

/// Convert two 128-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 128-bit vector containing UE5M3 FP8 elements
///    with saturation, zero-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     IF i < 8
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i - 8])
///     FI
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x bf16].
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_2bf16_uf8(__mmask16 __U, __m128bh __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvt2bf162uf8s_128((__v8bf)__A, (__v8bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing UE5M3 FP8 elements
///    with saturation. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF i < 16
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__B.bf16[i])
///   ELSE
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i - 16])
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_cvts_2bf16_uf8(__m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_vcvt2bf162uf8s_256((__v16bf)__A, (__v16bf)__B);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing UE5M3 FP8 elements
///    with saturation, merge-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i - 16])
///     FI
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x uf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_2bf16_uf8(__m256i __W, __mmask32 __U, __m256bh __A,
                         __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162uf8s_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)__W);
}

/// Convert two 256-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 256-bit vector containing UE5M3 FP8 elements
///    with saturation, zero-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     IF i < 16
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i - 16])
///     FI
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x bf16].
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 256-bit vector of [32 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_2bf16_uf8(__mmask32 __U, __m256bh __A, __m256bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvt2bf162uf8s_256((__v16bf)__A, (__v16bf)__B),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing UE5M3 FP8 elements
///    with saturation. Lower half comes from \a __B, upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF i < 32
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__B.bf16[i])
///   ELSE
///     dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i - 32])
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half).
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_cvts_2bf16_uf8(__m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_vcvt2bf162uf8s_512((__v32bf)__A, (__v32bf)__B);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing UE5M3 FP8 elements
///    with saturation, merge-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.uf8[i] := __W.uf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8S instruction.
///
/// \param __W
///    A 512-bit vector of [64 x uf8].
/// \param __U
///    A 64-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element from \a __W is taken instead.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_2bf16_uf8(__m512i __W, __mmask64 __U, __m512bh __A,
                         __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162uf8s_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)__W);
}

/// Convert two 512-bit vectors \a __A and \a __B containing packed BF16
///    floating-point elements to a 512-bit vector containing UE5M3 FP8 elements
///    with saturation, zero-masked by \a __U. Lower half comes from \a __B,
///    upper half from \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 63
///   IF __U[i]
///     IF i < 32
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__B.bf16[i])
///     ELSE
///       dst.uf8[i] := convert_bf16_to_uf8_saturate(__A.bf16[i - 32])
///     FI
///   ELSE
///     dst.uf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVT2BF162UF8S instruction.
///
/// \param __U
///    A 64-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x bf16].
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 512-bit vector of [64 x uf8] containing the converted elements from
///    \a __B (lower half) and \a __A (upper half). If the corresponding
///    mask bit is not set, element is zeroed.
static __inline__ __m512i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_2bf16_uf8(__mmask64 __U, __m512bh __A, __m512bh __B) {
  return (__m512i)__builtin_ia32_selectb_512(__U,
      (__v64qi)__builtin_ia32_vcvt2bf162uf8s_512((__v32bf)__A, (__v32bf)__B),
      (__v64qi)_mm512_setzero_si512());
}

/// Convert 128-bit vector \a __A containing packed E5M2 FP8 elements to a
///    128-bit vector containing BF16 floating-point elements. The conversion is
///    exact.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf16[i] := convert_bf8_to_bf16(__A.bf8[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF82BF16 instruction.
///
/// \param __A
///    A 128-bit vector of [16 x bf8].
/// \returns
///    A 128-bit vector of [8 x bf16] containing the converted elements from
///    \a __A.
static __inline__ __m128bh __DEFAULT_FN_ATTRS128 _mm_cvtbf8_pbh(__m128i __A) {
  return (__m128bh)__builtin_ia32_vcvtbf82bf16_128((__v16qi)__A);
}

/// Convert 128-bit vector \a __A containing packed E5M2 FP8 elements to a
///    128-bit vector containing BF16 floating-point elements, merging with
///    \a __W per \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf16[i] := convert_bf8_to_bf16(__A.bf8[i])
///   ELSE
///     dst.bf16[i] := __W.bf16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF82BF16 instruction.
///
/// \param __W
///    A 128-bit vector of [8 x bf16].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x bf8].
/// \returns
///    A 128-bit vector of [8 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element from \a __W is
///    taken instead.
static __inline__ __m128bh __DEFAULT_FN_ATTRS128
_mm_mask_cvtbf8_pbh(__m128bh __W, __mmask8 __U, __m128i __A) {
  return (__m128bh)__builtin_ia32_selectpbf_128(__U,
      (__v8bf)__builtin_ia32_vcvtbf82bf16_128((__v16qi)__A),
      (__v8bf)__W);
}

/// Convert 128-bit vector \a __A containing packed E5M2 FP8 elements to a
///    128-bit vector containing BF16 floating-point elements, zero-masked by
///    \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf16[i] := convert_bf8_to_bf16(__A.bf8[i])
///   ELSE
///     dst.bf16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF82BF16 instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [16 x bf8].
/// \returns
///    A 128-bit vector of [8 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m128bh __DEFAULT_FN_ATTRS128
_mm_maskz_cvtbf8_pbh(__mmask8 __U, __m128i __A) {
  return (__m128bh)__builtin_ia32_selectpbf_128(__U,
      (__v8bf)__builtin_ia32_vcvtbf82bf16_128((__v16qi)__A),
      (__v8bf)_mm_setzero_pbh());
}

/// Convert 128-bit vector \a __A containing packed E5M2 FP8 elements to a
///    256-bit vector containing BF16 floating-point elements. The conversion is
///    exact.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf16[i] := convert_bf8_to_bf16(__A.bf8[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF82BF16 instruction.
///
/// \param __A
///    A 128-bit vector of [16 x bf8].
/// \returns
///    A 256-bit vector of [16 x bf16] containing the converted elements from
///    \a __A.
static __inline__ __m256bh __DEFAULT_FN_ATTRS256
_mm256_cvtbf8_pbh(__m128i __A) {
  return (__m256bh)__builtin_ia32_vcvtbf82bf16_256((__v16qi)__A);
}

/// Convert 128-bit vector \a __A containing packed E5M2 FP8 elements to a
///    256-bit vector containing BF16 floating-point elements, merging with
///    \a __W per \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf16[i] := convert_bf8_to_bf16(__A.bf8[i])
///   ELSE
///     dst.bf16[i] := __W.bf16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF82BF16 instruction.
///
/// \param __W
///    A 256-bit vector of [16 x bf16].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x bf8].
/// \returns
///    A 256-bit vector of [16 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element from \a __W is
///    taken instead.
static __inline__ __m256bh __DEFAULT_FN_ATTRS256
_mm256_mask_cvtbf8_pbh(__m256bh __W, __mmask16 __U, __m128i __A) {
  return (__m256bh)__builtin_ia32_selectpbf_256(__U,
      (__v16bf)__builtin_ia32_vcvtbf82bf16_256((__v16qi)__A),
      (__v16bf)__W);
}

/// Convert 128-bit vector \a __A containing packed E5M2 FP8 elements to a
///    256-bit vector containing BF16 floating-point elements, zero-masked by
///    \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf16[i] := convert_bf8_to_bf16(__A.bf8[i])
///   ELSE
///     dst.bf16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF82BF16 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [16 x bf8].
/// \returns
///    A 256-bit vector of [16 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m256bh __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtbf8_pbh(__mmask16 __U, __m128i __A) {
  return (__m256bh)__builtin_ia32_selectpbf_256(__U,
      (__v16bf)__builtin_ia32_vcvtbf82bf16_256((__v16qi)__A),
      (__v16bf)_mm256_setzero_pbh());
}

/// Convert 256-bit vector \a __A containing packed E5M2 FP8 elements to a
///    512-bit vector containing BF16 floating-point elements. The conversion is
///    exact.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf16[i] := convert_bf8_to_bf16(__A.bf8[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF82BF16 instruction.
///
/// \param __A
///    A 256-bit vector of [32 x bf8].
/// \returns
///    A 512-bit vector of [32 x bf16] containing the converted elements from
///    \a __A.
static __inline__ __m512bh __DEFAULT_FN_ATTRS512
_mm512_cvtbf8_pbh(__m256i __A) {
  return (__m512bh)__builtin_ia32_vcvtbf82bf16_512((__v32qi)__A);
}

/// Convert 256-bit vector \a __A containing packed E5M2 FP8 elements to a
///    512-bit vector containing BF16 floating-point elements, merging with
///    \a __W per \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf16[i] := convert_bf8_to_bf16(__A.bf8[i])
///   ELSE
///     dst.bf16[i] := __W.bf16[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF82BF16 instruction.
///
/// \param __W
///    A 512-bit vector of [32 x bf16].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x bf8].
/// \returns
///    A 512-bit vector of [32 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element from \a __W is
///    taken instead.
static __inline__ __m512bh __DEFAULT_FN_ATTRS512
_mm512_mask_cvtbf8_pbh(__m512bh __W, __mmask32 __U, __m256i __A) {
  return (__m512bh)__builtin_ia32_selectpbf_512(__U,
      (__v32bf)__builtin_ia32_vcvtbf82bf16_512((__v32qi)__A),
      (__v32bf)__W);
}

/// Convert 256-bit vector \a __A containing packed E5M2 FP8 elements to a
///    512-bit vector containing BF16 floating-point elements, zero-masked by
///    \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf16[i] := convert_bf8_to_bf16(__A.bf8[i])
///   ELSE
///     dst.bf16[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBF82BF16 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [32 x bf8].
/// \returns
///    A 512-bit vector of [32 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m512bh __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtbf8_pbh(__mmask32 __U, __m256i __A) {
  return (__m512bh)__builtin_ia32_selectpbf_512(__U,
      (__v32bf)__builtin_ia32_vcvtbf82bf16_512((__v32qi)__A),
      (__v32bf)_mm512_setzero_pbh());
}

/// Convert 128-bit vector \a __A containing packed E4M3 FP8 elements to a
///    128-bit vector containing BF16 floating-point elements. The conversion is
///    exact.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf16[i] := convert_hf8_to_bf16(__A.hf8[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82BF16 instruction.
///
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 128-bit vector of [8 x bf16] containing the converted elements from
///    \a __A.
static __inline__ __m128bh __DEFAULT_FN_ATTRS128 _mm_cvthf8_pbh(__m128i __A) {
  return (__m128bh)__builtin_ia32_vcvthf82bf16_128((__v16qi)__A);
}

/// Convert 128-bit vector \a __A containing packed E4M3 FP8 elements to a
///    128-bit vector containing BF16 floating-point elements, merging with
///    \a __W per \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf16[i] := convert_hf8_to_bf16(__A.hf8[i])
///   ELSE
///     dst.bf16[i] := __W.bf16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82BF16 instruction.
///
/// \param __W
///    A 128-bit vector of [8 x bf16].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 128-bit vector of [8 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element from \a __W is
///    taken instead.
static __inline__ __m128bh __DEFAULT_FN_ATTRS128
_mm_mask_cvthf8_pbh(__m128bh __W, __mmask8 __U, __m128i __A) {
  return (__m128bh)__builtin_ia32_selectpbf_128(__U,
      (__v8bf)__builtin_ia32_vcvthf82bf16_128((__v16qi)__A),
      (__v8bf)__W);
}

/// Convert 128-bit vector \a __A containing packed E4M3 FP8 elements to a
///    128-bit vector containing BF16 floating-point elements, zero-masked by
///    \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf16[i] := convert_hf8_to_bf16(__A.hf8[i])
///   ELSE
///     dst.bf16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82BF16 instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 128-bit vector of [8 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m128bh __DEFAULT_FN_ATTRS128
_mm_maskz_cvthf8_pbh(__mmask8 __U, __m128i __A) {
  return (__m128bh)__builtin_ia32_selectpbf_128(__U,
      (__v8bf)__builtin_ia32_vcvthf82bf16_128((__v16qi)__A),
      (__v8bf)_mm_setzero_pbh());
}

/// Convert 128-bit vector \a __A containing packed E4M3 FP8 elements to a
///    256-bit vector containing BF16 floating-point elements. The conversion is
///    exact.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf16[i] := convert_hf8_to_bf16(__A.hf8[i])
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82BF16 instruction.
///
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 256-bit vector of [16 x bf16] containing the converted elements from
///    \a __A.
static __inline__ __m256bh __DEFAULT_FN_ATTRS256
_mm256_cvthf8_pbh(__m128i __A) {
  return (__m256bh)__builtin_ia32_vcvthf82bf16_256((__v16qi)__A);
}

/// Convert 128-bit vector \a __A containing packed E4M3 FP8 elements to a
///    256-bit vector containing BF16 floating-point elements, merging with
///    \a __W per \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf16[i] := convert_hf8_to_bf16(__A.hf8[i])
///   ELSE
///     dst.bf16[i] := __W.bf16[i]
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82BF16 instruction.
///
/// \param __W
///    A 256-bit vector of [16 x bf16].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 256-bit vector of [16 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element from \a __W is
///    taken instead.
static __inline__ __m256bh __DEFAULT_FN_ATTRS256
_mm256_mask_cvthf8_pbh(__m256bh __W, __mmask16 __U, __m128i __A) {
  return (__m256bh)__builtin_ia32_selectpbf_256(__U,
      (__v16bf)__builtin_ia32_vcvthf82bf16_256((__v16qi)__A),
      (__v16bf)__W);
}

/// Convert 128-bit vector \a __A containing packed E4M3 FP8 elements to a
///    256-bit vector containing BF16 floating-point elements, zero-masked by
///    \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf16[i] := convert_hf8_to_bf16(__A.hf8[i])
///   ELSE
///     dst.bf16[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:256] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82BF16 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [16 x hf8].
/// \returns
///    A 256-bit vector of [16 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m256bh __DEFAULT_FN_ATTRS256
_mm256_maskz_cvthf8_pbh(__mmask16 __U, __m128i __A) {
  return (__m256bh)__builtin_ia32_selectpbf_256(__U,
      (__v16bf)__builtin_ia32_vcvthf82bf16_256((__v16qi)__A),
      (__v16bf)_mm256_setzero_pbh());
}

/// Convert 256-bit vector \a __A containing packed E4M3 FP8 elements to a
///    512-bit vector containing BF16 floating-point elements. The conversion is
///    exact.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf16[i] := convert_hf8_to_bf16(__A.hf8[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82BF16 instruction.
///
/// \param __A
///    A 256-bit vector of [32 x hf8].
/// \returns
///    A 512-bit vector of [32 x bf16] containing the converted elements from
///    \a __A.
static __inline__ __m512bh __DEFAULT_FN_ATTRS512
_mm512_cvthf8_pbh(__m256i __A) {
  return (__m512bh)__builtin_ia32_vcvthf82bf16_512((__v32qi)__A);
}

/// Convert 256-bit vector \a __A containing packed E4M3 FP8 elements to a
///    512-bit vector containing BF16 floating-point elements, merging with
///    \a __W per \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf16[i] := convert_hf8_to_bf16(__A.hf8[i])
///   ELSE
///     dst.bf16[i] := __W.bf16[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82BF16 instruction.
///
/// \param __W
///    A 512-bit vector of [32 x bf16].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 256-bit vector of [32 x hf8].
/// \returns
///    A 512-bit vector of [32 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element from \a __W is
///    taken instead.
static __inline__ __m512bh __DEFAULT_FN_ATTRS512
_mm512_mask_cvthf8_pbh(__m512bh __W, __mmask32 __U, __m256i __A) {
  return (__m512bh)__builtin_ia32_selectpbf_512(__U,
      (__v32bf)__builtin_ia32_vcvthf82bf16_512((__v32qi)__A),
      (__v32bf)__W);
}

/// Convert 256-bit vector \a __A containing packed E4M3 FP8 elements to a
///    512-bit vector containing BF16 floating-point elements, zero-masked by
///    \a __U. The conversion is exact.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf16[i] := convert_hf8_to_bf16(__A.hf8[i])
///   ELSE
///     dst.bf16[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTHF82BF16 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [32 x hf8].
/// \returns
///    A 512-bit vector of [32 x bf16] containing the converted elements from
///    \a __A. If the corresponding mask bit is not set, element is zeroed.
static __inline__ __m512bh __DEFAULT_FN_ATTRS512
_mm512_maskz_cvthf8_pbh(__mmask32 __U, __m256i __A) {
  return (__m512bh)__builtin_ia32_selectpbf_512(__U,
      (__v32bf)__builtin_ia32_vcvthf82bf16_512((__v32qi)__A),
      (__v32bf)_mm512_setzero_pbh());
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A. Upper
///    elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf8[i] := convert_bf16_to_bf8_with_bias(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvtbiasbf16_bf8(__m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf8_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, merging with
///    \a __W per \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed. If the corresponding mask bit is not set, element
///    from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvtbiasbf16_bf8(__m128i __W, __mmask8 __U, __m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf8_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, zero-masked
///    by \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8 instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed. If the corresponding mask bit is not set, element is
///    zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvtbiasbf16_bf8(__mmask8 __U, __m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf8_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf8[i] := convert_bf16_to_bf8_with_bias(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvtbiasbf16_bf8(__m256i __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf8_256((__v16hu)__A,
                                                      (__v16bf)__B);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, merging with
///    \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvtbiasbf16_bf8(__m128i __W, __mmask16 __U, __m256i __A,
                            __m256bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbiasbf162bf8_256((__v16hu)__A, (__v16bf)__B),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtbiasbf16_bf8(__mmask16 __U, __m256i __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbiasbf162bf8_256((__v16hu)__A, (__v16bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf8[i] := convert_bf16_to_bf8_with_bias(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvtbiasbf16_bf8(__m512i __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_vcvtbiasbf162bf8_512(
      (__v32hu)__A, (__v32bf)__B);
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, merging with
///    \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvtbiasbf16_bf8(__m256i __W, __mmask32 __U, __m512i __A,
                            __m512bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbiasbf162bf8_512((__v32hu)__A, (__v32bf)__B),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtbiasbf16_bf8(__mmask32 __U, __m512i __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbiasbf162bf8_512((__v32hu)__A, (__v32bf)__B),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.bf8[i] := convert_bf16_to_bf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_biasbf16_bf8(__m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf8s_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, merging with \a __W per \a __U. Upper elements of the resulting
///    vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed. If the corresponding mask bit is not set, element
///    from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_biasbf16_bf8(__m128i __W, __mmask8 __U, __m128i __A,
                           __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf8s_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, zero-masked by \a __U. Upper elements of the resulting vector are
///    zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8S instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed. If the corresponding mask bit is not set, element is
///    zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_biasbf16_bf8(__mmask8 __U, __m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf8s_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.bf8[i] := convert_bf16_to_bf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_biasbf16_bf8(__m256i __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162bf8s_256((__v16hu)__A,
                                                       (__v16bf)__B);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x bf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_biasbf16_bf8(__m128i __W, __mmask16 __U, __m256i __A,
                              __m256bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbiasbf162bf8s_256((__v16hu)__A, (__v16bf)__B),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E5M2 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_biasbf16_bf8(__mmask16 __U, __m256i __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbiasbf162bf8s_256((__v16hu)__A, (__v16bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.bf8[i] := convert_bf16_to_bf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_biasbf16_bf8(__m512i __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_vcvtbiasbf162bf8s_512((__v32hu)__A,
                                                       (__v32bf)__B);
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := __W.bf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x bf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_biasbf16_bf8(__m256i __W, __mmask32 __U, __m512i __A,
                              __m512bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbiasbf162bf8s_512((__v32hu)__A, (__v32bf)__B),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E5M2 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.bf8[i] := convert_bf16_to_bf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.bf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162BF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x bf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_biasbf16_bf8(__mmask32 __U, __m512i __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbiasbf162bf8s_512((__v32hu)__A, (__v32bf)__B),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A. Upper
///    elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.hf8[i] := convert_bf16_to_hf8_with_bias(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8 instruction.
///
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvtbiasbf16_hf8(__m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162hf8_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, merging with
///    \a __W per \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed. If the corresponding mask bit is not set, element
///    from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvtbiasbf16_hf8(__m128i __W, __mmask8 __U, __m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162hf8_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, zero-masked
///    by \a __U. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8 instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed. If the corresponding mask bit is not set, element is
///    zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvtbiasbf16_hf8(__mmask8 __U, __m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162hf8_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.hf8[i] := convert_bf16_to_hf8_with_bias(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8 instruction.
///
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvtbiasbf16_hf8(__m256i __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162hf8_256((__v16hu)__A,
                                                      (__v16bf)__B);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, merging with
///    \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8 instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvtbiasbf16_hf8(__m128i __W, __mmask16 __U, __m256i __A,
                            __m256bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbiasbf162hf8_256((__v16hu)__A, (__v16bf)__B),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8 instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvtbiasbf16_hf8(__mmask16 __U, __m256i __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbiasbf162hf8_256((__v16hu)__A, (__v16bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.hf8[i] := convert_bf16_to_hf8_with_bias(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8 instruction.
///
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvtbiasbf16_hf8(__m512i __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_vcvtbiasbf162hf8_512((__v32hu)__A,
                                                      (__v32bf)__B);
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, merging with
///    \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8 instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvtbiasbf16_hf8(__m256i __W, __mmask32 __U, __m512i __A,
                            __m512bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbiasbf162hf8_512((__v32hu)__A, (__v32bf)__B),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements, using conversion biases
///    stored in the lower 8 bits of each 16-bit element of \a __A, zero-masked
///    by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8 instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvtbiasbf16_hf8(__mmask32 __U, __m512i __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbiasbf162hf8_512((__v32hu)__A, (__v32bf)__B),
      (__v32qi)_mm256_setzero_si256());
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A. Upper elements of the resulting vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   dst.hf8[i] := convert_bf16_to_hf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8S instruction.
///
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_cvts_biasbf16_hf8(__m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162hf8s_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)_mm_undefined_si128(), (__mmask8)-1);
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, merging with \a __W per \a __U. Upper elements of the resulting
///    vector are zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    An 8-bit merging mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed. If the corresponding mask bit is not set, element
///    from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_mask_cvts_biasbf16_hf8(__m128i __W, __mmask8 __U, __m128i __A,
                           __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162hf8s_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)__W, (__mmask8)__U);
}

/// Convert 128-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, zero-masked by \a __U. Upper elements of the resulting vector are
///    zeroed.
///
/// \code{.operation}
/// FOR i := 0 TO 7
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:64] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8S instruction.
///
/// \param __U
///    An 8-bit zeroing mask.
/// \param __A
///    A 128-bit vector of [8 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 128-bit vector of [8 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8]. Lower elements correspond to the
///    (converted) elements from \a __B, using biases from \a __A; upper
///    elements are zeroed. If the corresponding mask bit is not set, element is
///    zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS128
_mm_maskz_cvts_biasbf16_hf8(__mmask8 __U, __m128i __A, __m128bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162hf8s_128_mask(
      (__v8hu)__A, (__v8bf)__B, (__v16qi)_mm_setzero_si128(), (__mmask8)__U);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   dst.hf8[i] := convert_bf16_to_hf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8S instruction.
///
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_cvts_biasbf16_hf8(__m256i __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_vcvtbiasbf162hf8s_256((__v16hu)__A,
                                                       (__v16bf)__B);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8S instruction.
///
/// \param __W
///    A 128-bit vector of [16 x hf8].
/// \param __U
///    A 16-bit merging mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element from \a __W is taken instead.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_mask_cvts_biasbf16_hf8(__m128i __W, __mmask16 __U, __m256i __A,
                              __m256bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbiasbf162hf8s_256((__v16hu)__A, (__v16bf)__B),
      (__v16qi)__W);
}

/// Convert 256-bit vector \a __B containing packed BF16 floating-point elements
///    to a 128-bit vector containing E4M3 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 15
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
///
/// dst[MAX:128] := 0
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8S instruction.
///
/// \param __U
///    A 16-bit zeroing mask.
/// \param __A
///    A 256-bit vector of [16 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 256-bit vector of [16 x bf16].
/// \returns
///    A 128-bit vector of [16 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element is zeroed.
static __inline__ __m128i __DEFAULT_FN_ATTRS256
_mm256_maskz_cvts_biasbf16_hf8(__mmask16 __U, __m256i __A, __m256bh __B) {
  return (__m128i)__builtin_ia32_selectb_128(__U,
      (__v16qi)__builtin_ia32_vcvtbiasbf162hf8s_256((__v16hu)__A, (__v16bf)__B),
      (__v16qi)_mm_setzero_si128());
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   dst.hf8[i] := convert_bf16_to_hf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8S instruction.
///
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_cvts_biasbf16_hf8(__m512i __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_vcvtbiasbf162hf8s_512((__v32hu)__A,
                                                       (__v32bf)__B);
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, merging with \a __W per \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := __W.hf8[i]
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8S instruction.
///
/// \param __W
///    A 256-bit vector of [32 x hf8].
/// \param __U
///    A 32-bit merging mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element from \a __W is taken instead.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_mask_cvts_biasbf16_hf8(__m256i __W, __mmask32 __U, __m512i __A,
                              __m512bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbiasbf162hf8s_512((__v32hu)__A, (__v32bf)__B),
      (__v32qi)__W);
}

/// Convert 512-bit vector \a __B containing packed BF16 floating-point elements
///    to a 256-bit vector containing E4M3 FP8 elements with saturation, using
///    conversion biases stored in the lower 8 bits of each 16-bit element of
///    \a __A, zero-masked by \a __U.
///
/// \code{.operation}
/// FOR i := 0 TO 31
///   IF __U[i]
///     dst.hf8[i] := convert_bf16_to_hf8_with_bias_saturate(__A.byte[2 * i], __B.bf16[i])
///   ELSE
///     dst.hf8[i] := 0
///   FI
/// ENDFOR
/// \endcode
///
/// \headerfile <immintrin.h>
///
/// This intrinsic corresponds to the \c VCVTBIASBF162HF8S instruction.
///
/// \param __U
///    A 32-bit zeroing mask.
/// \param __A
///    A 512-bit vector of [32 x int16].
///    Only the lower 8 bits of each element are used, as an unsigned 8-bit
///    bias; the upper 8 bits are ignored.
/// \param __B
///    A 512-bit vector of [32 x bf16].
/// \returns
///    A 256-bit vector of [32 x hf8] containing the converted elements from
///    \a __B, using biases from \a __A. If the corresponding mask bit is not
///    set, element is zeroed.
static __inline__ __m256i __DEFAULT_FN_ATTRS512
_mm512_maskz_cvts_biasbf16_hf8(__mmask32 __U, __m512i __A, __m512bh __B) {
  return (__m256i)__builtin_ia32_selectb_256(__U,
      (__v32qi)__builtin_ia32_vcvtbiasbf162hf8s_512((__v32hu)__A, (__v32bf)__B),
      (__v32qi)_mm256_setzero_si256());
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
