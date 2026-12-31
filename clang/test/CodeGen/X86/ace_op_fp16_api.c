// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp16 \
// RUN: -emit-llvm -o - -Werror -pedantic | FileCheck %s

#include <immintrin.h>

void test_tile_ace_top2phps(__acetile *dst, __m512h a, __m512h b) {
  // CHECK-LABEL: @test_tile_ace_top2phps
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top2phps.internal(i16 16, i16 64, x86_amx [[T]], <32 x half> {{%.*}}, <32 x half> {{%.*}})
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top2phps(dst, a, b);
}
