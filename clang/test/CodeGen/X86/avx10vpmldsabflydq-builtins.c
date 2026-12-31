// RUN: %clang_cc1 -flax-vector-conversions=none -ffreestanding %s -triple=x86_64 -target-feature +avx10vpmldsabflydq -emit-llvm -o - -Wall -Werror | FileCheck %s
// RUN: %clang_cc1 -flax-vector-conversions=none -ffreestanding %s -triple=i686 -target-feature +avx10vpmldsabflydq -emit-llvm -o - -Wall -Werror | FileCheck %s

#include <immintrin.h>

__m128i test_mm_mldsabflydq_epi32(__m128i __A, __m128i __B, __m128i __C) {
  // CHECK-LABEL: @test_mm_mldsabflydq_epi32(
  // CHECK: call <4 x i32> @llvm.x86.avx10.vpmldsabflydq.128(<4 x i32> %{{.*}}, <4 x i32> %{{.*}}, <4 x i32> %{{.*}}, i32 0)
  return _mm_mldsabflydq_epi32(__A, __B, __C, 0);
}

__m256i test_mm256_mldsabflydq_epi32(__m256i __A, __m256i __B, __m256i __C) {
  // CHECK-LABEL: @test_mm256_mldsabflydq_epi32(
  // CHECK: call <8 x i32> @llvm.x86.avx10.vpmldsabflydq.256(<8 x i32> %{{.*}}, <8 x i32> %{{.*}}, <8 x i32> %{{.*}}, i32 23)
  return _mm256_mldsabflydq_epi32(__A, __B, __C, 23);
}

__m512i test_mm512_mldsabflydq_epi32(__m512i __A, __m512i __B, __m512i __C) {
  // CHECK-LABEL: @test_mm512_mldsabflydq_epi32(
  // CHECK: call <16 x i32> @llvm.x86.avx10.vpmldsabflydq.512(<16 x i32> %{{.*}}, <16 x i32> %{{.*}}, <16 x i32> %{{.*}}, i32 255)
  return _mm512_mldsabflydq_epi32(__A, __B, __C, 255);
}
