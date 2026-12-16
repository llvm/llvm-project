/*===------- avx10vpmldsabflydqintrin.h - AVX10 VPMLDSABFLYDQ --------------===
 *
 * Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
 * See https://llvm.org/LICENSE.txt for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 *===-----------------------------------------------------------------------===
 */
#ifndef __IMMINTRIN_H
#error                                                                         \
    "Never use <avx10vpmldsabflydqintrin.h> directly; include <immintrin.h> instead."
#endif // __IMMINTRIN_H

#ifndef __AVX10VPMLDSABFLYDQINTRIN_H
#define __AVX10VPMLDSABFLYDQINTRIN_H

/// Perform packed ML-DSA (NIST FIPS 204) butterfly operations on the
///    polynomial coefficients in \a A and \a B, using the twiddle factors in
///    \a C, and store the results in a 128-bit vector.
///
///    Each operand holds 25-bit signed values in the low bits of its
///    doubleword elements. Each quadword of the result holds the two 25-bit
///    signed outputs of one butterfly operation.
///
/// \headerfile <immintrin.h>
///
/// \code
/// __m128i _mm_mldsabflydq_epi32(__m128i A, __m128i B, __m128i C, const int M);
/// \endcode
///
/// This intrinsic corresponds to the \c VPMLDSABFLYDQ instruction.
///
/// \param A
///    A 128-bit vector of [4 x i32] containing the first butterfly operands.
/// \param B
///    A 128-bit vector of [4 x i32] containing the second butterfly operands.
/// \param C
///    A 128-bit vector of [4 x i32] containing the twiddle factors.
/// \param M
///    An immediate value that selects the operation. \n
///    Bits [1:0] select how the doublewords in \a C map to the twiddle
///    factors. \n
///    Bits [3:2] select how the doublewords in \a A and \a B map to the
///    butterfly operands. Values 0 and 1 use both \a A and \a B; values 2 and 3
///    use only \a B. \n
///    Bit [4] selects the Cooley-Tukey (NTT) butterfly when 0 and the
///    Gentleman-Sande (inverse NTT) butterfly when 1. \n
///    Bits [7:5] are reserved.
/// \returns
///    A 128-bit vector of [4 x i32] containing the results.
#define _mm_mldsabflydq_epi32(A, B, C, M)                                      \
  ((__m128i)__builtin_ia32_mldsabflydq128((__v4si)(__m128i)(A),                \
                                          (__v4si)(__m128i)(B),                \
                                          (__v4si)(__m128i)(C), (int)(M)))

/// Perform packed ML-DSA (NIST FIPS 204) butterfly operations on the
///    polynomial coefficients in \a A and \a B, using the twiddle factors in
///    \a C, and store the results in a 256-bit vector.
///
///    Each operand holds 25-bit signed values in the low bits of its
///    doubleword elements. Each quadword of the result holds the two 25-bit
///    signed outputs of one butterfly operation.
///
/// \headerfile <immintrin.h>
///
/// \code
/// __m256i _mm256_mldsabflydq_epi32(__m256i A, __m256i B, __m256i C,
///                                  const int M);
/// \endcode
///
/// This intrinsic corresponds to the \c VPMLDSABFLYDQ instruction.
///
/// \param A
///    A 256-bit vector of [8 x i32] containing the first butterfly operands.
/// \param B
///    A 256-bit vector of [8 x i32] containing the second butterfly operands.
/// \param C
///    A 256-bit vector of [8 x i32] containing the twiddle factors.
/// \param M
///    An immediate value that selects the operation. \n
///    Bits [1:0] select how the doublewords in \a C map to the twiddle
///    factors. \n
///    Bits [3:2] select how the doublewords in \a A and \a B map to the
///    butterfly operands. Values 0 and 1 use both \a A and \a B; values 2 and 3
///    use only \a B. \n
///    Bit [4] selects the Cooley-Tukey (NTT) butterfly when 0 and the
///    Gentleman-Sande (inverse NTT) butterfly when 1. \n
///    Bits [7:5] are reserved.
/// \returns
///    A 256-bit vector of [8 x i32] containing the results.
#define _mm256_mldsabflydq_epi32(A, B, C, M)                                   \
  ((__m256i)__builtin_ia32_mldsabflydq256((__v8si)(__m256i)(A),                \
                                          (__v8si)(__m256i)(B),                \
                                          (__v8si)(__m256i)(C), (int)(M)))

/// Perform packed ML-DSA (NIST FIPS 204) butterfly operations on the
///    polynomial coefficients in \a A and \a B, using the twiddle factors in
///    \a C, and store the results in a 512-bit vector.
///
///    Each operand holds 25-bit signed values in the low bits of its
///    doubleword elements. Each quadword of the result holds the two 25-bit
///    signed outputs of one butterfly operation.
///
/// \headerfile <immintrin.h>
///
/// \code
/// __m512i _mm512_mldsabflydq_epi32(__m512i A, __m512i B, __m512i C,
///                                  const int M);
/// \endcode
///
/// This intrinsic corresponds to the \c VPMLDSABFLYDQ instruction.
///
/// \param A
///    A 512-bit vector of [16 x i32] containing the first butterfly operands.
/// \param B
///    A 512-bit vector of [16 x i32] containing the second butterfly operands.
/// \param C
///    A 512-bit vector of [16 x i32] containing the twiddle factors.
/// \param M
///    An immediate value that selects the operation. \n
///    Bits [1:0] select how the doublewords in \a C map to the twiddle
///    factors. \n
///    Bits [3:2] select how the doublewords in \a A and \a B map to the
///    butterfly operands. Values 0 and 1 use both \a A and \a B; values 2 and 3
///    use only \a B. \n
///    Bit [4] selects the Cooley-Tukey (NTT) butterfly when 0 and the
///    Gentleman-Sande (inverse NTT) butterfly when 1. \n
///    Bits [7:5] are reserved.
/// \returns
///    A 512-bit vector of [16 x i32] containing the results.
#define _mm512_mldsabflydq_epi32(A, B, C, M)                                   \
  ((__m512i)__builtin_ia32_mldsabflydq512((__v16si)(__m512i)(A),               \
                                          (__v16si)(__m512i)(B),               \
                                          (__v16si)(__m512i)(C), (int)(M)))

#endif // __AVX10VPMLDSABFLYDQINTRIN_H
