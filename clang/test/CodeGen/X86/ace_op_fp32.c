// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp32 \
// RUN: -emit-llvm -o - -Werror -pedantic | FileCheck %s

#include <immintrin.h>

void test_tile_op1ps(__m512 a, __m512 b) {
  // CHECK-LABEL: @test_tile_op1ps
  // CHECK: call void @llvm.x86.acev2.top1ps(i8 4, <16 x float> %{{.*}}, <16 x float> %{{.*}}, i32 4)
  _tile_op1ps(4, a, b);
}

void test_tile_op1_round_ps(__m512 a, __m512 b) {
  // CHECK-LABEL: @test_tile_op1_round_ps
  // CHECK: call void @llvm.x86.acev2.top1ps(i8 4, <16 x float> %{{.*}}, <16 x float> %{{.*}}, i32 11)
  _tile_op1_round_ps(4, a, b, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
}
