// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +aceopfp16 \
// RUN: -emit-llvm -o - -Werror -pedantic | FileCheck %s

#include <immintrin.h>

void test_tile_op2ph_ps(__m512h a, __m512h b) {
  // CHECK-LABEL: @test_tile_op2ph_ps
  // CHECK: call void @llvm.x86.acev2.top2phps(i8 4, <32 x half> %{{.*}}, <32 x half> %{{.*}})
  _tile_op2ph_ps(4, a, b);
}
