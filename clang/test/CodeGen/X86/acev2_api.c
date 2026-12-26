// RUN: %clang_cc1 %s -flax-vector-conversions=none -ffreestanding -triple=x86_64-unknown-unknown \
// RUN: -target-feature +acev2 -emit-llvm -o - -Werror -pedantic | FileCheck %s

// Tests the ACE v2 APIs using the __acetile type (fixed 16x64 dimensions).

#include <immintrin.h>

void test_tile_ace_top4mxbsups(__acetile *dst, __m512i src1, __m512i src2) {
  // CHECK-LABEL: @test_tile_ace_top4mxbsups
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top4mxbsups.internal(i16 16, i16 64, i8 27, x86_amx [[T]], <64 x i8> {{%.*}}, <64 x i8> {{%.*}})
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top4mxbsups(dst, src1, src2, 27);
}

void test_tile_ace_top4mxbusps(__acetile *dst, __m512i src1, __m512i src2) {
  // CHECK-LABEL: @test_tile_ace_top4mxbusps
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top4mxbusps.internal(i16 16, i16 64, i8 27, x86_amx [[T]], <64 x i8> {{%.*}}, <64 x i8> {{%.*}})
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top4mxbusps(dst, src1, src2, 27);
}

void test_tile_ace_top4mxbuups(__acetile *dst, __m512i src1, __m512i src2) {
  // CHECK-LABEL: @test_tile_ace_top4mxbuups
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top4mxbuups.internal(i16 16, i16 64, i8 27, x86_amx [[T]], <64 x i8> {{%.*}}, <64 x i8> {{%.*}})
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top4mxbuups(dst, src1, src2, 27);
}

void test_tile_ace_top8fmxbf4ps(__acetile *dst, __m512i src1, __m512i src2) {
  // CHECK-LABEL: @test_tile_ace_top8fmxbf4ps
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top8fmxbf4ps.internal(i16 16, i16 64, i8 91, x86_amx [[T]], <64 x i8> {{%.*}}, <64 x i8> {{%.*}})
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top8fmxbf4ps(dst, src1, src2, 91);
}

void test_tile_ace_top8fmxnssps(__acetile *dst, __m512i src1, __m512i src2) {
  // CHECK-LABEL: @test_tile_ace_top8fmxnssps
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top8fmxnssps.internal(i16 16, i16 64, i8 91, x86_amx [[T]], <64 x i8> {{%.*}}, <64 x i8> {{%.*}})
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top8fmxnssps(dst, src1, src2, 91);
}

void test_tile_ace_top8fmxnsups(__acetile *dst, __m512i src1, __m512i src2) {
  // CHECK-LABEL: @test_tile_ace_top8fmxnsups
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top8fmxnsups.internal(i16 16, i16 64, i8 91, x86_amx [[T]], <64 x i8> {{%.*}}, <64 x i8> {{%.*}})
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top8fmxnsups(dst, src1, src2, 91);
}

void test_tile_ace_top8fmxnusps(__acetile *dst, __m512i src1, __m512i src2) {
  // CHECK-LABEL: @test_tile_ace_top8fmxnusps
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top8fmxnusps.internal(i16 16, i16 64, i8 91, x86_amx [[T]], <64 x i8> {{%.*}}, <64 x i8> {{%.*}})
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top8fmxnusps(dst, src1, src2, 91);
}

void test_tile_ace_top8fmxnuups(__acetile *dst, __m512i src1, __m512i src2) {
  // CHECK-LABEL: @test_tile_ace_top8fmxnuups
  // CHECK: [[T:%.*]] = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> {{%.*}})
  // CHECK: [[R:%.*]] = call x86_amx @llvm.x86.acev2.top8fmxnuups.internal(i16 16, i16 64, i8 91, x86_amx [[T]], <64 x i8> {{%.*}}, <64 x i8> {{%.*}})
  // CHECK: call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx [[R]])
  __tile_ace_top8fmxnuups(dst, src1, src2, 91);
}
