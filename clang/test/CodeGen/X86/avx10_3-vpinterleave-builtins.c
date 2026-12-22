// RUN: %clang_cc1 -O2 -flax-vector-conversions=none -ffreestanding %s \
// RUN: -triple=x86_64-linux-gnu -target-feature +avx10.3 \
// RUN: -emit-llvm -o - -Wall -Werror | \
// RUN: FileCheck %s
// RUN: %clang_cc1 -O2 -flax-vector-conversions=none -ffreestanding %s \
// RUN: -triple=i686-linux-gnu -target-feature +avx10.3 \
// RUN: -emit-llvm -o - -Wall -Werror | \
// RUN: FileCheck %s

#include <immintrin.h>

__m128i test_mm_interleavehi_epi8(__m128i A, __m128i B) {
  // CHECK-LABEL: @test_mm_interleavehi_epi8
  // CHECK: call <16 x i8> @llvm.x86.avx10.vpinterleavehb.128(<16 x i8> %{{.*}}, <16 x i8> %{{.*}})
  return _mm_interleavehi_epi8(A, B);
}

__m128i test_mm_mask_interleavehi_epi8(__m128i W, __mmask16 U, __m128i A,
                                      __m128i B) {
  // CHECK-LABEL: @test_mm_mask_interleavehi_epi8
  // CHECK: call <16 x i8> @llvm.x86.avx10.vpinterleavehb.128(<16 x i8> %{{.*}}, <16 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <16 x i1> %{{.*}}, <16 x i8> %{{.*}}, <16 x i8> %{{.*}}
  return _mm_mask_interleavehi_epi8(W, U, A, B);
}

__m128i test_mm_maskz_interleavehi_epi8(__mmask16 U, __m128i A, __m128i B) {
  // CHECK-LABEL: @test_mm_maskz_interleavehi_epi8
  // CHECK: call <16 x i8> @llvm.x86.avx10.vpinterleavehb.128(<16 x i8> %{{.*}}, <16 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <16 x i1> %{{.*}}, <16 x i8> %{{.*}}, <16 x i8> zeroinitializer
  return _mm_maskz_interleavehi_epi8(U, A, B);
}

__m256i test_mm256_interleavehi_epi8(__m256i A, __m256i B) {
  // CHECK-LABEL: @test_mm256_interleavehi_epi8
  // CHECK: call <32 x i8> @llvm.x86.avx10.vpinterleavehb.256(<32 x i8> %{{.*}}, <32 x i8> %{{.*}})
  return _mm256_interleavehi_epi8(A, B);
}

__m256i test_mm256_mask_interleavehi_epi8(__m256i W, __mmask32 U, __m256i A,
                                      __m256i B) {
  // CHECK-LABEL: @test_mm256_mask_interleavehi_epi8
  // CHECK: call <32 x i8> @llvm.x86.avx10.vpinterleavehb.256(<32 x i8> %{{.*}}, <32 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <32 x i1> %{{.*}}, <32 x i8> %{{.*}}, <32 x i8> %{{.*}}
  return _mm256_mask_interleavehi_epi8(W, U, A, B);
}

__m256i test_mm256_maskz_interleavehi_epi8(__mmask32 U, __m256i A, __m256i B) {
  // CHECK-LABEL: @test_mm256_maskz_interleavehi_epi8
  // CHECK: call <32 x i8> @llvm.x86.avx10.vpinterleavehb.256(<32 x i8> %{{.*}}, <32 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <32 x i1> %{{.*}}, <32 x i8> %{{.*}}, <32 x i8> zeroinitializer
  return _mm256_maskz_interleavehi_epi8(U, A, B);
}

__m512i test_mm512_interleavehi_epi8(__m512i A, __m512i B) {
  // CHECK-LABEL: @test_mm512_interleavehi_epi8
  // CHECK: call <64 x i8> @llvm.x86.avx10.vpinterleavehb.512(<64 x i8> %{{.*}}, <64 x i8> %{{.*}})
  return _mm512_interleavehi_epi8(A, B);
}

__m512i test_mm512_mask_interleavehi_epi8(__m512i W, __mmask64 U, __m512i A,
                                      __m512i B) {
  // CHECK-LABEL: @test_mm512_mask_interleavehi_epi8
  // CHECK: call <64 x i8> @llvm.x86.avx10.vpinterleavehb.512(<64 x i8> %{{.*}}, <64 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <64 x i1> %{{.*}}, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}
  return _mm512_mask_interleavehi_epi8(W, U, A, B);
}

__m512i test_mm512_maskz_interleavehi_epi8(__mmask64 U, __m512i A, __m512i B) {
  // CHECK-LABEL: @test_mm512_maskz_interleavehi_epi8
  // CHECK: call <64 x i8> @llvm.x86.avx10.vpinterleavehb.512(<64 x i8> %{{.*}}, <64 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <64 x i1> %{{.*}}, <64 x i8> %{{.*}}, <64 x i8> zeroinitializer
  return _mm512_maskz_interleavehi_epi8(U, A, B);
}

__m128i test_mm_interleavelo_epi8(__m128i A, __m128i B) {
  // CHECK-LABEL: @test_mm_interleavelo_epi8
  // CHECK: call <16 x i8> @llvm.x86.avx10.vpinterleavelb.128(<16 x i8> %{{.*}}, <16 x i8> %{{.*}})
  return _mm_interleavelo_epi8(A, B);
}

__m128i test_mm_mask_interleavelo_epi8(__m128i W, __mmask16 U, __m128i A,
                                      __m128i B) {
  // CHECK-LABEL: @test_mm_mask_interleavelo_epi8
  // CHECK: call <16 x i8> @llvm.x86.avx10.vpinterleavelb.128(<16 x i8> %{{.*}}, <16 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <16 x i1> %{{.*}}, <16 x i8> %{{.*}}, <16 x i8> %{{.*}}
  return _mm_mask_interleavelo_epi8(W, U, A, B);
}

__m128i test_mm_maskz_interleavelo_epi8(__mmask16 U, __m128i A, __m128i B) {
  // CHECK-LABEL: @test_mm_maskz_interleavelo_epi8
  // CHECK: call <16 x i8> @llvm.x86.avx10.vpinterleavelb.128(<16 x i8> %{{.*}}, <16 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <16 x i1> %{{.*}}, <16 x i8> %{{.*}}, <16 x i8> zeroinitializer
  return _mm_maskz_interleavelo_epi8(U, A, B);
}

__m256i test_mm256_interleavelo_epi8(__m256i A, __m256i B) {
  // CHECK-LABEL: @test_mm256_interleavelo_epi8
  // CHECK: call <32 x i8> @llvm.x86.avx10.vpinterleavelb.256(<32 x i8> %{{.*}}, <32 x i8> %{{.*}})
  return _mm256_interleavelo_epi8(A, B);
}

__m256i test_mm256_mask_interleavelo_epi8(__m256i W, __mmask32 U, __m256i A,
                                      __m256i B) {
  // CHECK-LABEL: @test_mm256_mask_interleavelo_epi8
  // CHECK: call <32 x i8> @llvm.x86.avx10.vpinterleavelb.256(<32 x i8> %{{.*}}, <32 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <32 x i1> %{{.*}}, <32 x i8> %{{.*}}, <32 x i8> %{{.*}}
  return _mm256_mask_interleavelo_epi8(W, U, A, B);
}

__m256i test_mm256_maskz_interleavelo_epi8(__mmask32 U, __m256i A, __m256i B) {
  // CHECK-LABEL: @test_mm256_maskz_interleavelo_epi8
  // CHECK: call <32 x i8> @llvm.x86.avx10.vpinterleavelb.256(<32 x i8> %{{.*}}, <32 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <32 x i1> %{{.*}}, <32 x i8> %{{.*}}, <32 x i8> zeroinitializer
  return _mm256_maskz_interleavelo_epi8(U, A, B);
}

__m512i test_mm512_interleavelo_epi8(__m512i A, __m512i B) {
  // CHECK-LABEL: @test_mm512_interleavelo_epi8
  // CHECK: call <64 x i8> @llvm.x86.avx10.vpinterleavelb.512(<64 x i8> %{{.*}}, <64 x i8> %{{.*}})
  return _mm512_interleavelo_epi8(A, B);
}

__m512i test_mm512_mask_interleavelo_epi8(__m512i W, __mmask64 U, __m512i A,
                                      __m512i B) {
  // CHECK-LABEL: @test_mm512_mask_interleavelo_epi8
  // CHECK: call <64 x i8> @llvm.x86.avx10.vpinterleavelb.512(<64 x i8> %{{.*}}, <64 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <64 x i1> %{{.*}}, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}
  return _mm512_mask_interleavelo_epi8(W, U, A, B);
}

__m512i test_mm512_maskz_interleavelo_epi8(__mmask64 U, __m512i A, __m512i B) {
  // CHECK-LABEL: @test_mm512_maskz_interleavelo_epi8
  // CHECK: call <64 x i8> @llvm.x86.avx10.vpinterleavelb.512(<64 x i8> %{{.*}}, <64 x i8> %{{.*}})
  // CHECK: %{{.*}} = select <64 x i1> %{{.*}}, <64 x i8> %{{.*}}, <64 x i8> zeroinitializer
  return _mm512_maskz_interleavelo_epi8(U, A, B);
}

__m128i test_mm_interleavehi_epi16(__m128i A, __m128i B) {
  // CHECK-LABEL: @test_mm_interleavehi_epi16
  // CHECK: call <8 x i16> @llvm.x86.avx10.vpinterleavehw.128(<8 x i16> %{{.*}}, <8 x i16> %{{.*}})
  return _mm_interleavehi_epi16(A, B);
}

__m128i test_mm_mask_interleavehi_epi16(__m128i W, __mmask8 U, __m128i A,
                                        __m128i B) {
  // CHECK-LABEL: @test_mm_mask_interleavehi_epi16
  // CHECK: call <8 x i16> @llvm.x86.avx10.vpinterleavehw.128(<8 x i16> %{{.*}}, <8 x i16> %{{.*}})
  // CHECK: %{{.*}} = select <8 x i1> %{{.*}}, <8 x i16> %{{.*}}, <8 x i16> %{{.*}}
  return _mm_mask_interleavehi_epi16(W, U, A, B);
}

__m128i test_mm_maskz_interleavehi_epi16(__mmask8 U, __m128i A, __m128i B) {
  // CHECK-LABEL: @test_mm_maskz_interleavehi_epi16
  // CHECK: call <8 x i16> @llvm.x86.avx10.vpinterleavehw.128(<8 x i16> %{{.*}}, <8 x i16> %{{.*}})
  // CHECK: %{{.*}} = select <8 x i1> %{{.*}}, <8 x i16> %{{.*}}, <8 x i16> zeroinitializer
  return _mm_maskz_interleavehi_epi16(U, A, B);
}

__m256i test_mm256_interleavehi_epi16(__m256i A, __m256i B) {
  // CHECK-LABEL: @test_mm256_interleavehi_epi16
  // CHECK: call <16 x i16> @llvm.x86.avx10.vpinterleavehw.256(<16 x i16> %{{.*}}, <16 x i16> %{{.*}})
  return _mm256_interleavehi_epi16(A, B);
}

__m256i test_mm256_mask_interleavehi_epi16(__m256i W, __mmask16 U, __m256i A,
                                           __m256i B) {
  // CHECK-LABEL: @test_mm256_mask_interleavehi_epi16
  // CHECK: call <16 x i16> @llvm.x86.avx10.vpinterleavehw.256(<16 x i16> %{{.*}}, <16 x i16> %{{.*}})
  // CHECK: %{{.*}} = select <16 x i1> %{{.*}}, <16 x i16> %{{.*}}, <16 x i16> %{{.*}}
  return _mm256_mask_interleavehi_epi16(W, U, A, B);
}

__m256i test_mm256_maskz_interleavehi_epi16(__mmask16 U, __m256i A,
                                            __m256i B) {
  // CHECK-LABEL: @test_mm256_maskz_interleavehi_epi16
  // CHECK: call <16 x i16> @llvm.x86.avx10.vpinterleavehw.256(<16 x i16> %{{.*}}, <16 x i16> %{{.*}})
  // CHECK: %{{.*}} = select <16 x i1> %{{.*}}, <16 x i16> %{{.*}}, <16 x i16> zeroinitializer
  return _mm256_maskz_interleavehi_epi16(U, A, B);
}

__m512i test_mm512_interleavehi_epi16(__m512i A, __m512i B) {
  // CHECK-LABEL: @test_mm512_interleavehi_epi16
  // CHECK: call <32 x i16> @llvm.x86.avx10.vpinterleavehw.512(<32 x i16> %{{.*}}, <32 x i16> %{{.*}})
  return _mm512_interleavehi_epi16(A, B);
}

__m512i test_mm512_mask_interleavehi_epi16(__m512i W, __mmask32 U, __m512i A,
                                           __m512i B) {
  // CHECK-LABEL: @test_mm512_mask_interleavehi_epi16
  // CHECK: call <32 x i16> @llvm.x86.avx10.vpinterleavehw.512(<32 x i16> %{{.*}}, <32 x i16> %{{.*}})
  // CHECK: %{{.*}} = select <32 x i1> %{{.*}}, <32 x i16> %{{.*}}, <32 x i16> %{{.*}}
  return _mm512_mask_interleavehi_epi16(W, U, A, B);
}

__m512i test_mm512_maskz_interleavehi_epi16(__mmask32 U, __m512i A,
                                            __m512i B) {
  // CHECK-LABEL: @test_mm512_maskz_interleavehi_epi16
  // CHECK: call <32 x i16> @llvm.x86.avx10.vpinterleavehw.512(<32 x i16> %{{.*}}, <32 x i16> %{{.*}})
  // CHECK: %{{.*}} = select <32 x i1> %{{.*}}, <32 x i16> %{{.*}}, <32 x i16> zeroinitializer
  return _mm512_maskz_interleavehi_epi16(U, A, B);
}

__m128i test_mm_interleavelo_epi16(__m128i A, __m128i B) {
  // CHECK-LABEL: @test_mm_interleavelo_epi16
  // CHECK: call <8 x i16> @llvm.x86.avx10.vpinterleavelw.128(<8 x i16> %{{.*}}, <8 x i16> %{{.*}})
  return _mm_interleavelo_epi16(A, B);
}

__m128i test_mm_mask_interleavelo_epi16(__m128i W, __mmask8 U, __m128i A,
                                        __m128i B) {
  // CHECK-LABEL: @test_mm_mask_interleavelo_epi16
  // CHECK: call <8 x i16> @llvm.x86.avx10.vpinterleavelw.128(<8 x i16> %{{.*}}, <8 x i16> %{{.*}})
  // CHECK: [[K:%.*]] = bitcast i8 %U to <8 x i1>
  // CHECK: %{{.*}} = select <8 x i1> [[K]], <8 x i16> %{{.*}}, <8 x i16> %{{.*}}
  return _mm_mask_interleavelo_epi16(W, U, A, B);
}

__m128i test_mm_maskz_interleavelo_epi16(__mmask8 U, __m128i A, __m128i B) {
  // CHECK-LABEL: @test_mm_maskz_interleavelo_epi16
  // CHECK: call <8 x i16> @llvm.x86.avx10.vpinterleavelw.128(<8 x i16> %{{.*}}, <8 x i16> %{{.*}})
  // CHECK: [[K:%.*]] = bitcast i8 %U to <8 x i1>
  // CHECK: %{{.*}} = select <8 x i1> [[K]], <8 x i16> %{{.*}}, <8 x i16> zeroinitializer
  return _mm_maskz_interleavelo_epi16(U, A, B);
}

__m256i test_mm256_interleavelo_epi16(__m256i A, __m256i B) {
  // CHECK-LABEL: @test_mm256_interleavelo_epi16
  // CHECK: call <16 x i16> @llvm.x86.avx10.vpinterleavelw.256(<16 x i16> %{{.*}}, <16 x i16> %{{.*}})
  return _mm256_interleavelo_epi16(A, B);
}

__m256i test_mm256_mask_interleavelo_epi16(__m256i W, __mmask16 U, __m256i A,
                                           __m256i B) {
  // CHECK-LABEL: @test_mm256_mask_interleavelo_epi16
  // CHECK: call <16 x i16> @llvm.x86.avx10.vpinterleavelw.256(<16 x i16> %{{.*}}, <16 x i16> %{{.*}})
  // CHECK: [[K:%.*]] = bitcast i16 %U to <16 x i1>
  // CHECK: %{{.*}} = select <16 x i1> [[K]], <16 x i16> %{{.*}}, <16 x i16> %{{.*}}
  return _mm256_mask_interleavelo_epi16(W, U, A, B);
}

__m256i test_mm256_maskz_interleavelo_epi16(__mmask16 U, __m256i A,
                                            __m256i B) {
  // CHECK-LABEL: @test_mm256_maskz_interleavelo_epi16
  // CHECK: call <16 x i16> @llvm.x86.avx10.vpinterleavelw.256(<16 x i16> %{{.*}}, <16 x i16> %{{.*}})
  // CHECK: [[K:%.*]] = bitcast i16 %U to <16 x i1>
  // CHECK: %{{.*}} = select <16 x i1> [[K]], <16 x i16> %{{.*}}, <16 x i16> zeroinitializer
  return _mm256_maskz_interleavelo_epi16(U, A, B);
}

__m512i test_mm512_interleavelo_epi16(__m512i A, __m512i B) {
  // CHECK-LABEL: @test_mm512_interleavelo_epi16
  // CHECK: call <32 x i16> @llvm.x86.avx10.vpinterleavelw.512(<32 x i16> %{{.*}}, <32 x i16> %{{.*}})
  return _mm512_interleavelo_epi16(A, B);
}

__m512i test_mm512_mask_interleavelo_epi16(__m512i W, __mmask32 U, __m512i A,
                                           __m512i B) {
  // CHECK-LABEL: @test_mm512_mask_interleavelo_epi16
  // CHECK: call <32 x i16> @llvm.x86.avx10.vpinterleavelw.512(<32 x i16> %{{.*}}, <32 x i16> %{{.*}})
  // CHECK: [[K:%.*]] = bitcast i32 %U to <32 x i1>
  // CHECK: %{{.*}} = select <32 x i1> [[K]], <32 x i16> %{{.*}}, <32 x i16> %{{.*}}
  return _mm512_mask_interleavelo_epi16(W, U, A, B);
}

__m512i test_mm512_maskz_interleavelo_epi16(__mmask32 U, __m512i A,
                                            __m512i B) {
  // CHECK-LABEL: @test_mm512_maskz_interleavelo_epi16
  // CHECK: call <32 x i16> @llvm.x86.avx10.vpinterleavelw.512(<32 x i16> %{{.*}}, <32 x i16> %{{.*}})
  // CHECK: [[K:%.*]] = bitcast i32 %U to <32 x i1>
  // CHECK: %{{.*}} = select <32 x i1> [[K]], <32 x i16> %{{.*}}, <32 x i16> zeroinitializer
  return _mm512_maskz_interleavelo_epi16(U, A, B);
}
