// RUN: %clang_cc1 %s -flax-vector-conversions=none -ffreestanding -triple=x86_64 -target-feature +avx10vpmldsabflydq \
// RUN: -verify -fsyntax-only
// RUN: %clang_cc1 %s -flax-vector-conversions=none -ffreestanding -triple=i386 -target-feature +avx10vpmldsabflydq \
// RUN: -verify -fsyntax-only

#include <immintrin.h>

__m128i test_mm_mldsabflydq_epi32(__m128i __A, __m128i __B, __m128i __C) {
  return _mm_mldsabflydq_epi32(__A, __B, __C, 256); // expected-error {{argument value 256 is outside the valid range [0, 255]}}
}

__m256i test_mm256_mldsabflydq_epi32(__m256i __A, __m256i __B, __m256i __C) {
  return _mm256_mldsabflydq_epi32(__A, __B, __C, -1); // expected-error {{argument value -1 is outside the valid range [0, 255]}}
}

__m512i test_mm512_mldsabflydq_epi32(__m512i __A, __m512i __B, __m512i __C, int __M) {
  return _mm512_mldsabflydq_epi32(__A, __B, __C, __M); // expected-error {{argument to '__builtin_ia32_mldsabflydq512' must be a constant integer}}
}
