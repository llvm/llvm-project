// RUN: %clang_cc1 %s -flax-vector-conversions=none -ffreestanding -triple=x86_64 -target-feature +avx10.2 \
// RUN: -emit-llvm -o - -Wno-invalid-feature-combination -Wall -Werror | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir %s -flax-vector-conversions=none -ffreestanding -triple=x86_64 -target-feature +avx10.2 -emit-llvm -o - -Wno-invalid-feature-combination -Wall -Werror | FileCheck %s %}
// RUN: %clang_cc1 %s -flax-vector-conversions=none -ffreestanding -triple=i386 -target-feature +avx10.2 \
// RUN: -emit-llvm -o - -Wno-invalid-feature-combination -Wall -Werror | FileCheck %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir %s -flax-vector-conversions=none -ffreestanding -triple=i386 -target-feature +avx10.2 -emit-llvm -o - -Wno-invalid-feature-combination -Wall -Werror | FileCheck %s %}

#include <immintrin.h>


__m256h test_mm256_cvtbf8_ph(__m128i A) {
  // CHECK-LABEL: @test_mm256_cvtbf8_ph
  // CHECK: sext <16 x i8> %{{.*}} to <16 x i16>
  // CHECK: @llvm.x86.avx2.pslli.w
  // CHECK: ret <16 x half> %{{.*}}
  return _mm256_cvtbf8_ph(A);
}


__m256h test_mm256_mask_cvtbf8_ph(__m256h S, __mmask16 M, __m128i A) {
  // CHECK-LABEL: @test_mm256_mask_cvtbf8_ph
  // CHECK: sext <16 x i8> %{{.*}} to <16 x i16>
  // CHECK: @llvm.x86.avx2.pslli.w
  // CHECK: select <16 x i1> %{{.*}}, <16 x i16> %{{.*}}, <16 x i16> %{{.*}}
  // CHECK: ret <16 x half> %{{.*}}
  return _mm256_mask_cvtbf8_ph(S, M, A);
}


__m256h test_mm256_maskz_cvtbf8_ph(__mmask16 M, __m128i A) {
  // CHECK-LABEL: @test_mm256_maskz_cvtbf8_ph
  // CHECK: sext <16 x i8> %{{.*}} to <16 x i16>
  // CHECK: select <16 x i1> %{{.*}}, <16 x i16> %{{.*}}, <16 x i16> %{{.*}}
  // CHECK: @llvm.x86.avx2.pslli.w
  // CHECK: ret <16 x half> %{{.*}}
  return _mm256_maskz_cvtbf8_ph(M, A);
}


__m128h test_mm_cvtbf8_ph(__m128i A) {
  // CHECK-LABEL: @test_mm_cvtbf8_ph
  // CHECK: sext <8 x i8> %{{.*}} to <8 x i16>
  // CHECK: @llvm.x86.sse2.pslli.w
  // CHECK: ret <8 x half> %{{.*}}
  return _mm_cvtbf8_ph(A);
}


__m128h test_mm_mask_cvtbf8_ph(__m128h S, __mmask8 M, __m128i A) {
  // CHECK-LABEL: @test_mm_mask_cvtbf8_ph
  // CHECK: sext <8 x i8> %{{.*}} to <8 x i16>
  // CHECK: @llvm.x86.sse2.pslli.w
  // CHECK: select <8 x i1> %{{.*}}, <8 x i16> %{{.*}}, <8 x i16> %{{.*}}
  // CHECK: ret <8 x half> %{{.*}}
  return _mm_mask_cvtbf8_ph(S, M, A);
}


__m128h test_mm_maskz_cvtbf8_ph(__mmask8 M, __m128i A) {
  // CHECK-LABEL: @test_mm_maskz_cvtbf8_ph
  // CHECK: sext <8 x i8> %{{.*}} to <8 x i16>
  // CHECK: select <8 x i1> %{{.*}}, <8 x i16> %{{.*}}, <8 x i16> %{{.*}}
  // CHECK: @llvm.x86.sse2.pslli.w
  // CHECK: ret <8 x half> %{{.*}}
  return _mm_maskz_cvtbf8_ph(M, A);
}
