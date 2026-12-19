// REQUIRES: aarch64-registered-target || arm-registered-target

// RUN:                   %clang_cc1_cg_arm64_neon -disable-O0-optnone -flax-vector-conversions=none           -emit-llvm -o - %s | opt -S -passes=mem2reg,sroa,instcombine | FileCheck %s --check-prefixes=LLVM
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -disable-O0-optnone -flax-vector-conversions=none -fclangir -emit-llvm -o - %s | opt -S -passes=mem2reg,sroa,instcombine | FileCheck %s --check-prefixes=LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -disable-O0-optnone -flax-vector-conversions=none -fclangir -emit-cir  -o - %s |                               FileCheck %s --check-prefixes=CIR %}

//=============================================================================
// NOTES
//
// Tests for vector extract intrinsics: extract vector from a pair of vectors.
//
// This file contains tests that were originally located in
//  *  clang/test/CodeGen/AArch64/neon-extract.c,
//  *  clang/test/CodeGen/AArch64/poly64.c,
//  *  clang/test/CodeGen/AArch64/fp8-intrinsics/acle_neon_fp8_untyped.c.
// The main difference is the use of RUN lines that enable ClangIR lowering;
// therefore only builtins currently supported by ClangIR are tested here.
// Once ClangIR support is complete, this file is intended to replace the
// original test file.
//
// ACLE section headings based on v2025Q2 of the ACLE specification:
//  * https://arm-software.github.io/acle/neon_intrinsics/advsimd.html
//
//=============================================================================

#include <arm_neon.h>

//===------------------------------------------------------===//
// 2.1.9.8 Extract vector from a pair of vectors
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#extract-vector-from-a-pair-of-vectors
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vext_s8(
// CIR-LABEL: @test_vext_s8(
int8x8_t test_vext_s8(int8x8_t a, int8x8_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i] : !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[B]], <8 x i32> <i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9>
  // LLVM: ret <8 x i8> [[VEXT]]
  return vext_s8(a, b, 2);
}

// LLVM-LABEL: @test_vext_s16(
// CIR-LABEL: @test_vext_s16(
int16x4_t test_vext_s16(int16x4_t a, int16x4_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<4 x !s16i>) [#cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i] : !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[B]], <4 x i32> <i32 3, i32 4, i32 5, i32 6>
  // LLVM: ret <4 x i16> [[VEXT]]
  return vext_s16(a, b, 3);
}

// LLVM-LABEL: @test_vext_s32(
// CIR-LABEL: @test_vext_s32(
int32x2_t test_vext_s32(int32x2_t a, int32x2_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<2 x !s32i>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i] : !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[B]], <2 x i32> <i32 1, i32 2>
  // LLVM: ret <2 x i32> [[VEXT]]
  return vext_s32(a, b, 1);
}

// LLVM-LABEL: @test_vext_s64(
// CIR-LABEL: @test_vext_s64(
int64x1_t test_vext_s64(int64x1_t a, int64x1_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<1 x !s64i>) [#cir.int<0> : !s32i] : !cir.vector<1 x !s64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
  // LLVM: ret <1 x i64> [[A]]
  return vext_s64(a, b, 0);
}

// LLVM-LABEL: @test_vextq_s8(
// CIR-LABEL: @test_vextq_s8(
int8x16_t test_vextq_s8(int8x16_t a, int8x16_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<16 x !s8i>) [#cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i, #cir.int<16> : !s32i, #cir.int<17> : !s32i] : !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <16 x i8> [[A]], <16 x i8> [[B]], <16 x i32> <i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15, i32 16, i32 17>
  // LLVM: ret <16 x i8> [[VEXT]]
  return vextq_s8(a, b, 2);
}

// LLVM-LABEL: @test_vextq_s16(
// CIR-LABEL: @test_vextq_s16(
int16x8_t test_vextq_s16(int16x8_t a, int16x8_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s16i>) [#cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i] : !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <8 x i16> [[A]], <8 x i16> [[B]], <8 x i32> <i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10>
  // LLVM: ret <8 x i16> [[VEXT]]
  return vextq_s16(a, b, 3);
}

// LLVM-LABEL: @test_vextq_s32(
// CIR-LABEL: @test_vextq_s32(
int32x4_t test_vextq_s32(int32x4_t a, int32x4_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<4 x !s32i>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i] : !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <4 x i32> [[A]], <4 x i32> [[B]], <4 x i32> <i32 1, i32 2, i32 3, i32 4>
  // LLVM: ret <4 x i32> [[VEXT]]
  return vextq_s32(a, b, 1);
}

// LLVM-LABEL: @test_vextq_s64(
// CIR-LABEL: @test_vextq_s64(
int64x2_t test_vextq_s64(int64x2_t a, int64x2_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<2 x !s64i>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i] : !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <2 x i64> [[A]], <2 x i64> [[B]], <2 x i32> <i32 1, i32 2>
  // LLVM: ret <2 x i64> [[VEXT]]
  return vextq_s64(a, b, 1);
}

// LLVM-LABEL: @test_vext_u8(
// CIR-LABEL: @test_vext_u8(
uint8x8_t test_vext_u8(uint8x8_t a, uint8x8_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !u8i>) [#cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i] : !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[B]], <8 x i32> <i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9>
  // LLVM: ret <8 x i8> [[VEXT]]
  return vext_u8(a, b, 2);
}

// LLVM-LABEL: @test_vext_u16(
// CIR-LABEL: @test_vext_u16(
uint16x4_t test_vext_u16(uint16x4_t a, uint16x4_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<4 x !u16i>) [#cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i] : !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[B]], <4 x i32> <i32 3, i32 4, i32 5, i32 6>
  // LLVM: ret <4 x i16> [[VEXT]]
  return vext_u16(a, b, 3);
}

// LLVM-LABEL: @test_vext_u32(
// CIR-LABEL: @test_vext_u32(
uint32x2_t test_vext_u32(uint32x2_t a, uint32x2_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<2 x !u32i>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i] : !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[B]], <2 x i32> <i32 1, i32 2>
  // LLVM: ret <2 x i32> [[VEXT]]
  return vext_u32(a, b, 1);
}

// LLVM-LABEL: @test_vext_u64(
// CIR-LABEL: @test_vext_u64(
uint64x1_t test_vext_u64(uint64x1_t a, uint64x1_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<1 x !u64i>) [#cir.int<0> : !s32i] : !cir.vector<1 x !u64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
  // LLVM: ret <1 x i64> [[A]]
  return vext_u64(a, b, 0);
}

// LLVM-LABEL: @test_vextq_u8(
// CIR-LABEL: @test_vextq_u8(
uint8x16_t test_vextq_u8(uint8x16_t a, uint8x16_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<16 x !u8i>) [#cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i, #cir.int<16> : !s32i, #cir.int<17> : !s32i] : !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <16 x i8> [[A]], <16 x i8> [[B]], <16 x i32> <i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15, i32 16, i32 17>
  // LLVM: ret <16 x i8> [[VEXT]]
  return vextq_u8(a, b, 2);
}

// LLVM-LABEL: @test_vextq_u16(
// CIR-LABEL: @test_vextq_u16(
uint16x8_t test_vextq_u16(uint16x8_t a, uint16x8_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !u16i>) [#cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i] : !cir.vector<8 x !u16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <8 x i16> [[A]], <8 x i16> [[B]], <8 x i32> <i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10>
  // LLVM: ret <8 x i16> [[VEXT]]
  return vextq_u16(a, b, 3);
}

// LLVM-LABEL: @test_vextq_u32(
// CIR-LABEL: @test_vextq_u32(
uint32x4_t test_vextq_u32(uint32x4_t a, uint32x4_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<4 x !u32i>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i] : !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <4 x i32> [[A]], <4 x i32> [[B]], <4 x i32> <i32 1, i32 2, i32 3, i32 4>
  // LLVM: ret <4 x i32> [[VEXT]]
  return vextq_u32(a, b, 1);
}

// LLVM-LABEL: @test_vextq_u64(
// CIR-LABEL: @test_vextq_u64(
uint64x2_t test_vextq_u64(uint64x2_t a, uint64x2_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<2 x !u64i>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i] : !cir.vector<2 x !u64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <2 x i64> [[A]], <2 x i64> [[B]], <2 x i32> <i32 1, i32 2>
  // LLVM: ret <2 x i64> [[VEXT]]
  return vextq_u64(a, b, 1);
}

// LLVM-LABEL: @test_vext_f32(
// CIR-LABEL: @test_vext_f32(
float32x2_t test_vext_f32(float32x2_t a, float32x2_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<2 x !cir.float>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i] : !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x float> {{.*}} [[A:%.*]], <2 x float> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <2 x float> [[A]], <2 x float> [[B]], <2 x i32> <i32 1, i32 2>
  // LLVM: ret <2 x float> [[VEXT]]
  return vext_f32(a, b, 1);
}

// LLVM-LABEL: @test_vext_f64(
// CIR-LABEL: @test_vext_f64(
float64x1_t test_vext_f64(float64x1_t a, float64x1_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<1 x !cir.double>) [#cir.int<0> : !s32i] : !cir.vector<1 x !cir.double>

  // LLVM-SAME: <1 x double> {{.*}} [[A:%.*]], <1 x double> {{.*}} [[B:%.*]])
  // LLVM: ret <1 x double> [[A]]
  return vext_f64(a, b, 0);
}

// LLVM-LABEL: @test_vextq_f32(
// CIR-LABEL: @test_vextq_f32(
float32x4_t test_vextq_f32(float32x4_t a, float32x4_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<4 x !cir.float>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i] : !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x float> {{.*}} [[A:%.*]], <4 x float> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <4 x float> [[A]], <4 x float> [[B]], <4 x i32> <i32 1, i32 2, i32 3, i32 4>
  // LLVM: ret <4 x float> [[VEXT]]
  return vextq_f32(a, b, 1);
}

// LLVM-LABEL: @test_vextq_f64(
// CIR-LABEL: @test_vextq_f64(
float64x2_t test_vextq_f64(float64x2_t a, float64x2_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<2 x !cir.double>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i] : !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x double> {{.*}} [[A:%.*]], <2 x double> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <2 x double> [[A]], <2 x double> [[B]], <2 x i32> <i32 1, i32 2>
  // LLVM: ret <2 x double> [[VEXT]]
  return vextq_f64(a, b, 1);
}

// LLVM-LABEL: @test_vext_p8(
// CIR-LABEL: @test_vext_p8(
poly8x8_t test_vext_p8(poly8x8_t a, poly8x8_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i] : !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[B]], <8 x i32> <i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9>
  // LLVM: ret <8 x i8> [[VEXT]]
  return vext_p8(a, b, 2);
}

// LLVM-LABEL: @test_vext_p16(
// CIR-LABEL: @test_vext_p16(
poly16x4_t test_vext_p16(poly16x4_t a, poly16x4_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<4 x !s16i>) [#cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i] : !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[B]], <4 x i32> <i32 3, i32 4, i32 5, i32 6>
  // LLVM: ret <4 x i16> [[VEXT]]
  return vext_p16(a, b, 3);
}

// LLVM-LABEL: @test_vextq_p8(
// CIR-LABEL: @test_vextq_p8(
poly8x16_t test_vextq_p8(poly8x16_t a, poly8x16_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<16 x !s8i>) [#cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i, #cir.int<16> : !s32i, #cir.int<17> : !s32i] : !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <16 x i8> [[A]], <16 x i8> [[B]], <16 x i32> <i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15, i32 16, i32 17>
  // LLVM: ret <16 x i8> [[VEXT]]
  return vextq_p8(a, b, 2);
}

// LLVM-LABEL: @test_vextq_p16(
// CIR-LABEL: @test_vextq_p16(
poly16x8_t test_vextq_p16(poly16x8_t a, poly16x8_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s16i>) [#cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i] : !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <8 x i16> [[A]], <8 x i16> [[B]], <8 x i32> <i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10>
  // LLVM: ret <8 x i16> [[VEXT]]
  return vextq_p16(a, b, 3);
}

// LLVM-LABEL: @test_vext_p64(
// CIR-LABEL: @test_vext_p64(
poly64x1_t test_vext_p64(poly64x1_t a, poly64x1_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<1 x !u64i>) [#cir.int<0> : !s32i] : !cir.vector<1 x !u64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
  // LLVM: ret <1 x i64> [[A]]
  return vext_u64(a, b, 0);
}

// LLVM-LABEL: @test_vextq_p64(
// CIR-LABEL: @test_vextq_p64(
poly64x2_t test_vextq_p64(poly64x2_t a, poly64x2_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<2 x !s64i>) [#cir.int<1> : !s32i, #cir.int<2> : !s32i] : !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <2 x i64> [[A]], <2 x i64> [[B]], <2 x i32> <i32 1, i32 2>
  // LLVM: ret <2 x i64> [[VEXT]]
  return vextq_p64(a, b, 1);
}

// LLVM-LABEL: @test_vext_mf8(
// CIR-LABEL: @test_vext_mf8(
mfloat8x8_t test_vext_mf8(mfloat8x8_t a, mfloat8x8_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !cir.mfp8>) [#cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i] : !cir.vector<8 x !cir.mfp8>

  // LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]], <8 x i8> {{.*}}[[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[B]], <8 x i32> <i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14>
  // LLVM: ret <8 x i8> [[VEXT]]
  return vext_mf8(a, b, 7);
}

// LLVM-LABEL: @test_vextq_mf8(
// CIR-LABEL: @test_vextq_mf8(
mfloat8x16_t test_vextq_mf8(mfloat8x16_t a, mfloat8x16_t b) {
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<16 x !cir.mfp8>) [#cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i, #cir.int<16> : !s32i, #cir.int<17> : !s32i, #cir.int<18> : !s32i, #cir.int<19> : !s32i, #cir.int<20> : !s32i, #cir.int<21> : !s32i, #cir.int<22> : !s32i] : !cir.vector<16 x !cir.mfp8>

  // LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]], <16 x i8> {{.*}}[[B:%.*]])
  // LLVM: [[VEXT:%.*]] = shufflevector <16 x i8> [[A]], <16 x i8> [[B]], <16 x i32> <i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15, i32 16, i32 17, i32 18, i32 19, i32 20, i32 21, i32 22>
  // LLVM: ret <16 x i8> [[VEXT]]
  return vextq_mf8(a, b, 7);
}
