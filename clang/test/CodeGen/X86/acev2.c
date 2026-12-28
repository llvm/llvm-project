// RUN: %clang_cc1 %s -ffreestanding -triple=x86_64-unknown-unknown -target-feature +acev2 \
// RUN: -emit-llvm -o - -Werror -pedantic | FileCheck %s

// Tests macro-based ACE v2 intrinsics emit correct LLVM IR.

#include <immintrin.h>

// The outer products take the accumulator tile by ID and two ZMM sources.
void test_acev2_outer_products(__m512i i1, __m512i i2) {
  // CHECK: call void @llvm.x86.acev2.top4mxbsups(i8 0, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}, i8 25)
  // CHECK: call void @llvm.x86.acev2.top4mxbusps(i8 1, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}, i8 25)
  // CHECK: call void @llvm.x86.acev2.top4mxbuups(i8 2, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}, i8 25)
  // CHECK: call void @llvm.x86.acev2.top8fmxbf4ps(i8 3, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}, i8 83)
  // CHECK: call void @llvm.x86.acev2.top8fmxnssps(i8 4, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}, i8 83)
  // CHECK: call void @llvm.x86.acev2.top8fmxnsups(i8 5, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}, i8 83)
  // CHECK: call void @llvm.x86.acev2.top8fmxnusps(i8 6, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}, i8 83)
  // CHECK: call void @llvm.x86.acev2.top8fmxnuups(i8 7, <64 x i8> %{{.*}}, <64 x i8> %{{.*}}, i8 83)
  _tile_op4mxbsu_ps(0, i1, i2, _MM_ACE_SCALE_A(1) | _MM_ACE_SCALE_B(3));
  _tile_op4mxbus_ps(1, i1, i2, _MM_ACE_SCALE_A(1) | _MM_ACE_SCALE_B(3));
  _tile_op4mxbuu_ps(2, i1, i2, _MM_ACE_SCALE_A(1) | _MM_ACE_SCALE_B(3));
  _tile_op8fmxbf4_ps(3, i1, i2, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(2) | _MM_ACE_SCALE_E5M3);
  _tile_op8fmxnss_ps(4, i1, i2, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(2) | _MM_ACE_SCALE_E5M3);
  _tile_op8fmxnsu_ps(5, i1, i2, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(2) | _MM_ACE_SCALE_E5M3);
  _tile_op8fmxnus_ps(6, i1, i2, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(2) | _MM_ACE_SCALE_E5M3);
  _tile_op8fmxnuu_ps(7, i1, i2, _MM_ACE_SCALE_A(3) | _MM_ACE_SCALE_B(2) | _MM_ACE_SCALE_E5M3);
}
