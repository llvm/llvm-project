// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp32 \
// RUN: -emit-llvm -o - -Werror -pedantic | FileCheck %s

#include <immintrin.h>

void test_tile_ace_top1ps(__acetile *dst, __m512 a, __m512 b) {
  // CHECK-LABEL: @test_tile_ace_top1ps
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top1ps.internal(i16 16, i16 64, x86_amx [[T]], <16 x float> {{%.*}}, <16 x float> {{%.*}}, i32 4)
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top1ps(dst, a, b);
}

void test_tile_ace_top1ps_round(__acetile *dst, __m512 a, __m512 b) {
  // CHECK-LABEL: @test_tile_ace_top1ps_round
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top1ps.internal(i16 16, i16 64, x86_amx [[T]], <16 x float> {{%.*}}, <16 x float> {{%.*}}, i32 10)
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top1ps_round(dst, a, b, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
}
