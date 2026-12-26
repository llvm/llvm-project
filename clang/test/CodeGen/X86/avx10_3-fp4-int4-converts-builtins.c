// RUN: %clang_cc1 -flax-vector-conversions=none -ffreestanding -O2 %s -triple=x86_64 -target-feature +avx10.3 -emit-llvm -o - -Wall -Werror | FileCheck %s
// RUN: %clang_cc1 -flax-vector-conversions=none -ffreestanding -O2 %s -triple=i686 -target-feature +avx10.3 -emit-llvm -o - -Wall -Werror | FileCheck %s

#include <immintrin.h>

// CHECK-LABEL: @test_mm_cvts_ph_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtph2bf4s128(<8 x half> %{{.*}})
//
__m128i test_mm_cvts_ph_bf4(__m128h a) {
  return _mm_cvts_ph_bf4(a);
}

// CHECK-LABEL: @test_mm256_cvts_ph_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtph2bf4s256(<16 x half> %{{.*}})
//
__m128i test_mm256_cvts_ph_bf4(__m256h a) {
  return _mm256_cvts_ph_bf4(a);
}

// CHECK-LABEL: @test_mm512_cvts_ph_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtph2bf4s512(<32 x half> %{{.*}})
//
__m128i test_mm512_cvts_ph_bf4(__m512h a) {
  return _mm512_cvts_ph_bf4(a);
}

// CHECK-LABEL: @test_mm_cvts_ph_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtph2sns128(<8 x half> %{{.*}})
//
__m128i test_mm_cvts_ph_epi4(__m128h a) {
  return _mm_cvts_ph_epi4(a);
}

// CHECK-LABEL: @test_mm256_cvts_ph_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtph2sns256(<16 x half> %{{.*}})
//
__m128i test_mm256_cvts_ph_epi4(__m256h a) {
  return _mm256_cvts_ph_epi4(a);
}

// CHECK-LABEL: @test_mm512_cvts_ph_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtph2sns512(<32 x half> %{{.*}})
//
__m128i test_mm512_cvts_ph_epi4(__m512h a) {
  return _mm512_cvts_ph_epi4(a);
}

// CHECK-LABEL: @test_mm_cvts_ph_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtph2uns128(<8 x half> %{{.*}})
//
__m128i test_mm_cvts_ph_epu4(__m128h a) {
  return _mm_cvts_ph_epu4(a);
}

// CHECK-LABEL: @test_mm256_cvts_ph_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtph2uns256(<16 x half> %{{.*}})
//
__m128i test_mm256_cvts_ph_epu4(__m256h a) {
  return _mm256_cvts_ph_epu4(a);
}

// CHECK-LABEL: @test_mm512_cvts_ph_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtph2uns512(<32 x half> %{{.*}})
//
__m128i test_mm512_cvts_ph_epu4(__m512h a) {
  return _mm512_cvts_ph_epu4(a);
}

// CHECK-LABEL: @test_mm_cvts_2ph_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2ph2bf4s128(<8 x half> %{{.*}}, <8 x half> %{{.*}})
//
__m128i test_mm_cvts_2ph_bf4(__m128h a, __m128h b) {
  return _mm_cvts_2ph_bf4(a, b);
}

// CHECK-LABEL: @test_mm256_cvts_2ph_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2ph2bf4s256(<16 x half> %{{.*}}, <16 x half> %{{.*}})
//
__m128i test_mm256_cvts_2ph_bf4(__m256h a, __m256h b) {
  return _mm256_cvts_2ph_bf4(a, b);
}

// CHECK-LABEL: @test_mm512_cvts_2ph_bf4(
// CHECK:      call <32 x i8> @llvm.x86.avx10.vcvt2ph2bf4s512(<32 x half> %{{.*}}, <32 x half> %{{.*}})
//
__m256i test_mm512_cvts_2ph_bf4(__m512h a, __m512h b) {
  return _mm512_cvts_2ph_bf4(a, b);
}

// CHECK-LABEL: @test_mm_cvts_2ph_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2ph2sns128(<8 x half> %{{.*}}, <8 x half> %{{.*}})
//
__m128i test_mm_cvts_2ph_epi4(__m128h a, __m128h b) {
  return _mm_cvts_2ph_epi4(a, b);
}

// CHECK-LABEL: @test_mm256_cvts_2ph_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2ph2sns256(<16 x half> %{{.*}}, <16 x half> %{{.*}})
//
__m128i test_mm256_cvts_2ph_epi4(__m256h a, __m256h b) {
  return _mm256_cvts_2ph_epi4(a, b);
}

// CHECK-LABEL: @test_mm512_cvts_2ph_epi4(
// CHECK:      call <32 x i8> @llvm.x86.avx10.vcvt2ph2sns512(<32 x half> %{{.*}}, <32 x half> %{{.*}})
//
__m256i test_mm512_cvts_2ph_epi4(__m512h a, __m512h b) {
  return _mm512_cvts_2ph_epi4(a, b);
}

// CHECK-LABEL: @test_mm_cvts_2ph_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2ph2uns128(<8 x half> %{{.*}}, <8 x half> %{{.*}})
//
__m128i test_mm_cvts_2ph_epu4(__m128h a, __m128h b) {
  return _mm_cvts_2ph_epu4(a, b);
}

// CHECK-LABEL: @test_mm256_cvts_2ph_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2ph2uns256(<16 x half> %{{.*}}, <16 x half> %{{.*}})
//
__m128i test_mm256_cvts_2ph_epu4(__m256h a, __m256h b) {
  return _mm256_cvts_2ph_epu4(a, b);
}

// CHECK-LABEL: @test_mm512_cvts_2ph_epu4(
// CHECK:      call <32 x i8> @llvm.x86.avx10.vcvt2ph2uns512(<32 x half> %{{.*}}, <32 x half> %{{.*}})
//
__m256i test_mm512_cvts_2ph_epu4(__m512h a, __m512h b) {
  return _mm512_cvts_2ph_epu4(a, b);
}

// CHECK-LABEL: @test_mm_cvts_biasph_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbiasph2bf4s128(<8 x i16> %{{.*}}, <8 x half> %{{.*}})
//
__m128i test_mm_cvts_biasph_bf4(__m128i a, __m128h b) {
  return _mm_cvts_biasph_bf4(a, b);
}

// CHECK-LABEL: @test_mm256_cvts_biasph_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbiasph2bf4s256(<16 x i16> %{{.*}}, <16 x half> %{{.*}})
//
__m128i test_mm256_cvts_biasph_bf4(__m256i a, __m256h b) {
  return _mm256_cvts_biasph_bf4(a, b);
}

// CHECK-LABEL: @test_mm512_cvts_biasph_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbiasph2bf4s512(<32 x i16> %{{.*}}, <32 x half> %{{.*}})
//
__m128i test_mm512_cvts_biasph_bf4(__m512i a, __m512h b) {
  return _mm512_cvts_biasph_bf4(a, b);
}

// CHECK-LABEL: @test_mm_cvts_bf16_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbf162bf4s128(<8 x bfloat> %{{.*}})
//
__m128i test_mm_cvts_bf16_bf4(__m128bh a) {
  return _mm_cvts_bf16_bf4(a);
}

// CHECK-LABEL: @test_mm256_cvts_bf16_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbf162bf4s256(<16 x bfloat> %{{.*}})
//
__m128i test_mm256_cvts_bf16_bf4(__m256bh a) {
  return _mm256_cvts_bf16_bf4(a);
}

// CHECK-LABEL: @test_mm512_cvts_bf16_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbf162bf4s512(<32 x bfloat> %{{.*}})
//
__m128i test_mm512_cvts_bf16_bf4(__m512bh a) {
  return _mm512_cvts_bf16_bf4(a);
}

// CHECK-LABEL: @test_mm_cvts_bf16_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbf162sns128(<8 x bfloat> %{{.*}})
//
__m128i test_mm_cvts_bf16_epi4(__m128bh a) {
  return _mm_cvts_bf16_epi4(a);
}

// CHECK-LABEL: @test_mm256_cvts_bf16_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbf162sns256(<16 x bfloat> %{{.*}})
//
__m128i test_mm256_cvts_bf16_epi4(__m256bh a) {
  return _mm256_cvts_bf16_epi4(a);
}

// CHECK-LABEL: @test_mm512_cvts_bf16_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbf162sns512(<32 x bfloat> %{{.*}})
//
__m128i test_mm512_cvts_bf16_epi4(__m512bh a) {
  return _mm512_cvts_bf16_epi4(a);
}

// CHECK-LABEL: @test_mm_cvts_bf16_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbf162uns128(<8 x bfloat> %{{.*}})
//
__m128i test_mm_cvts_bf16_epu4(__m128bh a) {
  return _mm_cvts_bf16_epu4(a);
}

// CHECK-LABEL: @test_mm256_cvts_bf16_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbf162uns256(<16 x bfloat> %{{.*}})
//
__m128i test_mm256_cvts_bf16_epu4(__m256bh a) {
  return _mm256_cvts_bf16_epu4(a);
}

// CHECK-LABEL: @test_mm512_cvts_bf16_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbf162uns512(<32 x bfloat> %{{.*}})
//
__m128i test_mm512_cvts_bf16_epu4(__m512bh a) {
  return _mm512_cvts_bf16_epu4(a);
}

// CHECK-LABEL: @test_mm_cvts_2bf16_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2bf162bf4s128(<8 x bfloat> %{{.*}}, <8 x bfloat> %{{.*}})
//
__m128i test_mm_cvts_2bf16_bf4(__m128bh a, __m128bh b) {
  return _mm_cvts_2bf16_bf4(a, b);
}

// CHECK-LABEL: @test_mm256_cvts_2bf16_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2bf162bf4s256(<16 x bfloat> %{{.*}}, <16 x bfloat> %{{.*}})
//
__m128i test_mm256_cvts_2bf16_bf4(__m256bh a, __m256bh b) {
  return _mm256_cvts_2bf16_bf4(a, b);
}

// CHECK-LABEL: @test_mm512_cvts_2bf16_bf4(
// CHECK:      call <32 x i8> @llvm.x86.avx10.vcvt2bf162bf4s512(<32 x bfloat> %{{.*}}, <32 x bfloat> %{{.*}})
//
__m256i test_mm512_cvts_2bf16_bf4(__m512bh a, __m512bh b) {
  return _mm512_cvts_2bf16_bf4(a, b);
}

// CHECK-LABEL: @test_mm_cvts_2bf16_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2bf162sns128(<8 x bfloat> %{{.*}}, <8 x bfloat> %{{.*}})
//
__m128i test_mm_cvts_2bf16_epi4(__m128bh a, __m128bh b) {
  return _mm_cvts_2bf16_epi4(a, b);
}

// CHECK-LABEL: @test_mm256_cvts_2bf16_epi4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2bf162sns256(<16 x bfloat> %{{.*}}, <16 x bfloat> %{{.*}})
//
__m128i test_mm256_cvts_2bf16_epi4(__m256bh a, __m256bh b) {
  return _mm256_cvts_2bf16_epi4(a, b);
}

// CHECK-LABEL: @test_mm512_cvts_2bf16_epi4(
// CHECK:      call <32 x i8> @llvm.x86.avx10.vcvt2bf162sns512(<32 x bfloat> %{{.*}}, <32 x bfloat> %{{.*}})
//
__m256i test_mm512_cvts_2bf16_epi4(__m512bh a, __m512bh b) {
  return _mm512_cvts_2bf16_epi4(a, b);
}

// CHECK-LABEL: @test_mm_cvts_2bf16_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2bf162uns128(<8 x bfloat> %{{.*}}, <8 x bfloat> %{{.*}})
//
__m128i test_mm_cvts_2bf16_epu4(__m128bh a, __m128bh b) {
  return _mm_cvts_2bf16_epu4(a, b);
}

// CHECK-LABEL: @test_mm256_cvts_2bf16_epu4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvt2bf162uns256(<16 x bfloat> %{{.*}}, <16 x bfloat> %{{.*}})
//
__m128i test_mm256_cvts_2bf16_epu4(__m256bh a, __m256bh b) {
  return _mm256_cvts_2bf16_epu4(a, b);
}

// CHECK-LABEL: @test_mm512_cvts_2bf16_epu4(
// CHECK:      call <32 x i8> @llvm.x86.avx10.vcvt2bf162uns512(<32 x bfloat> %{{.*}}, <32 x bfloat> %{{.*}})
//
__m256i test_mm512_cvts_2bf16_epu4(__m512bh a, __m512bh b) {
  return _mm512_cvts_2bf16_epu4(a, b);
}

// CHECK-LABEL: @test_mm_cvts_biasbf16_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbiasbf162bf4s128(<8 x i16> %{{.*}}, <8 x bfloat> %{{.*}})
//
__m128i test_mm_cvts_biasbf16_bf4(__m128i a, __m128bh b) {
  return _mm_cvts_biasbf16_bf4(a, b);
}

// CHECK-LABEL: @test_mm256_cvts_biasbf16_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbiasbf162bf4s256(<16 x i16> %{{.*}}, <16 x bfloat> %{{.*}})
//
__m128i test_mm256_cvts_biasbf16_bf4(__m256i a, __m256bh b) {
  return _mm256_cvts_biasbf16_bf4(a, b);
}

// CHECK-LABEL: @test_mm512_cvts_biasbf16_bf4(
// CHECK:      call <16 x i8> @llvm.x86.avx10.vcvtbiasbf162bf4s512(<32 x i16> %{{.*}}, <32 x bfloat> %{{.*}})
//
__m128i test_mm512_cvts_biasbf16_bf4(__m512i a, __m512bh b) {
  return _mm512_cvts_biasbf16_bf4(a, b);
}
