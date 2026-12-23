// REQUIRES: aarch64-registered-target || arm-registered-target

// RUN:                   %clang_cc1_cg_arm64_neon           -emit-llvm %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa | FileCheck %s --check-prefixes=ALL,LLVM
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -fclangir -emit-llvm %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa | FileCheck %s --check-prefixes=ALL,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -fclangir -emit-cir  %s -disable-O0-optnone |                               FileCheck %s --check-prefixes=ALL,CIR %}

//=============================================================================
// NOTES
//
// This file contains tests that were originally located in
//  *  clang/test/CodeGen/AArch64/neon-intrinsics.c,
//  *  clang/test/CodeGen/AArch64/neon-misc.c.
// The main difference is the use of RUN lines that enable ClangIR lowering;
// therefore only builtins currently supported by ClangIR are tested here.
// Once ClangIR support is complete, this file is intended to replace the
// original test file.
//
// ACLE section headings based on v2025Q2 of the ACLE specification:
//  * https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#bitwise-equal-to-zero
//
// Different labels for CIR stem from an additional function call that is
// present at the AST and CIR levels, but is inlined at the LLVM IR level.
//
//=============================================================================

#include <arm_neon.h>

//===------------------------------------------------------===//
// 2.1.1.13.5  Maximum across vector (IEEE754)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#maximum-across-vector-ieee754
//===------------------------------------------------------===//

//ALL-LABEL: @test_vmaxnmv_f32(
float32_t test_vmaxnmv_f32(float32x2_t a) {
  //CIR: cir.call @vmaxnmv_f32

  // LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
  // LLVM:  [[VMAXNMV_F32_I:%.*]] = call float @llvm.aarch64.neon.fmaxnmv.f32.v2f32(<2 x float> [[A]])
  // LLVM: ret float [[VMAXNMV_F32_I]]
  return vmaxnmv_f32(a);
}

// ALL-LABEL: @test_vmaxnmvq_f32(
float32_t test_vmaxnmvq_f32(float32x4_t a) {
  //CIR: cir.call @vmaxnmvq_f32

  // LLVM-SAME: <4 x float> {{.*}}[[A:%.*]])
  // LLVM:      [[VMAXNMVQ_F32_I:%.*]] = call float @llvm.aarch64.neon.fmaxnmv.f32.v4f32(<4 x float> [[A]])
  // LLVM:      ret float [[VMAXNMVQ_F32_I]]
  return vmaxnmvq_f32(a);
}

// ALL-LABEL: @test_vmaxnmvq_f64(
float64_t test_vmaxnmvq_f64(float64x2_t a) {
  //CIR: cir.call @vmaxnmvq_f64

  // LLVM-SAME: <2 x double> {{.*}}[[A:%.*]])
  // LLVM:      [[VMAXNMVQ_F64_I:%.*]] = call double @llvm.aarch64.neon.fmaxnmv.f64.v2f64(<2 x double> [[A]])
  // LLVM:      ret double [[VMAXNMVQ_F64_I]]
  return vmaxnmvq_f64(a);
}

//===------------------------------------------------------===//
// 2.1.3.2.7  Vector saturating rounding shift right and narrow
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-saturating-rounding-shift-right-and-narrow
//===------------------------------------------------------===//

// LLVM-LABEL: define dso_local i8 @test_vqrshrunh_n_s16(
uint8_t test_vqrshrunh_n_s16(int16_t a) {
  // CIR:  {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqrshrun"

  // LLVM-SAME: i16 {{.*}} [[A:%.*]])
  // LLVM:    [[TMP0:%.*]] = insertelement <8 x i16> poison, i16 [[A]], i64 0
  // LLVM:    [[VQRSHRUNH_N_S16:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqrshrun.v8i8(<8 x i16> [[TMP0]], i32 8)
  // LLVM:    [[TMP1:%.*]] = extractelement <8 x i8> [[VQRSHRUNH_N_S16]], i64 0
  // LLVM:    ret i8 [[TMP1]]
  return (uint8_t)vqrshrunh_n_s16(a, 8);
}

// LLVM-LABEL: define dso_local i16 @test_vqrshruns_n_s32(
uint16_t test_vqrshruns_n_s32(int32_t a) {
  // CIR:  {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqrshrun"

  // LLVM-SAME: i32 {{.*}} [[A:%.*]])
  // LLVM:    [[TMP0:%.*]] = insertelement <4 x i32> poison, i32 [[A]], i64 0
  // LLVM:    [[VQRSHRUNS_N_S32:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrshrun.v4i16(<4 x i32> [[TMP0]], i32 16)
  // LLVM:    [[TMP1:%.*]] = extractelement <4 x i16> [[VQRSHRUNS_N_S32]], i64 0
  // LLVM:    ret i16 [[TMP1]]
  return (uint16_t)vqrshruns_n_s32(a, 16);
}

// LLVM-LABEL: define dso_local i8 @test_vqrshrnh_n_s16(
int8_t test_vqrshrnh_n_s16(int16_t a) {
  // CIR:  {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqrshrn"

  // LLVM-SAME: i16 {{.*}} [[A:%.*]])
  // LLVM:    [[TMP0:%.*]] = insertelement <8 x i16> poison, i16 [[A]], i64 0
  // LLVM:    [[VQRSHRNH_N_S16:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqrshrn.v8i8(<8 x i16> [[TMP0]], i32 8)
  // LLVM:    [[TMP1:%.*]] = extractelement <8 x i8> [[VQRSHRNH_N_S16]], i64 0
  // LLVM:    ret i8 [[TMP1]]
  return (int8_t)vqrshrnh_n_s16(a, 8);
}

// LLVM-LABEL: define dso_local i16 @test_vqrshrns_n_s32(
int16_t test_vqrshrns_n_s32(int32_t a) {
  // CIR:  {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqrshrn"

  // LLVM-SAME: i32 {{.*}} [[A:%.*]])
  // LLVM:    [[TMP0:%.*]] = insertelement <4 x i32> poison, i32 [[A]], i64 0
  // LLVM:    [[VQRSHRNS_N_S32:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrshrn.v4i16(<4 x i32> [[TMP0]], i32 16)
  // LLVM:    [[TMP1:%.*]] = extractelement <4 x i16> [[VQRSHRNS_N_S32]], i64 0
  // LLVM:    ret i16 [[TMP1]]
  return (int16_t)vqrshrns_n_s32(a, 16);
}

// LLVM-LABEL: define dso_local i8 @test_vqrshrnh_n_u16(
uint8_t test_vqrshrnh_n_u16(uint16_t a) {
  // CIR:  {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqrshrn"

  // LLVM-SAME: i16 {{.*}} [[A:%.*]])
  // LLVM:    [[TMP0:%.*]] = insertelement <8 x i16> poison, i16 [[A]], i64 0
  // LLVM:    [[VQRSHRNH_N_U16:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqrshrn.v8i8(<8 x i16> [[TMP0]], i32 8)
  // LLVM:    [[TMP1:%.*]] = extractelement <8 x i8> [[VQRSHRNH_N_U16]], i64 0
  // LLVM:    ret i8 [[TMP1]]
  return (uint8_t)vqrshrnh_n_u16(a, 8);
}

// LLVM-LABEL: define dso_local i16 @test_vqrshrns_n_u32(
uint16_t test_vqrshrns_n_u32(uint32_t a) {
  // CIR:  {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqrshrn"

  // LLVM-SAME: i32 {{.*}} [[A:%.*]])
  // LLVM:    [[TMP0:%.*]] = insertelement <4 x i32> poison, i32 [[A]], i64 0
  // LLVM:    [[VQRSHRNS_N_U32:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqrshrn.v4i16(<4 x i32> [[TMP0]], i32 16)
  // LLVM:    [[TMP1:%.*]] = extractelement <4 x i16> [[VQRSHRNS_N_U32]], i64 0
  // LLVM:    ret i16 [[TMP1]]
  return (uint16_t)vqrshrns_n_u32(a, 16);
}

// ALL-LABEL: @test_vqrshrun_n_s16(
uint8x8_t test_vqrshrun_n_s16(int16x8_t a) {
  // CIR:   cir.call_llvm_intrinsic "aarch64.neon.sqrshrun"

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM:      {{.*}} = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM:      [[TMP:%.*]] = bitcast <16 x i8> {{.*}} to <8 x i16>
  // LLVM:      [[VQRSHRUN_N1:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqrshrun.v8i8(<8 x i16> [[TMP]], i32 3)
  // LLVM:      ret <8 x i8> [[VQRSHRUN_N1]]
  return vqrshrun_n_s16(a, 3);
}

// ALL-LABEL: @test_vqrshrun_n_s32(
uint16x4_t test_vqrshrun_n_s32(int32x4_t a) {
  // CIR:   cir.call_llvm_intrinsic "aarch64.neon.sqrshrun"

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM:      [[BC1:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM:      [[BC2:%.*]] = bitcast <16 x i8> [[BC1]] to <4 x i32>
  // LLVM:      [[VQRSHRUN_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrshrun.v4i16(<4 x i32> [[BC2]], i32 9)
  // LLVM:      ret <4 x i16> [[VQRSHRUN_N1]]
  return vqrshrun_n_s32(a, 9);
}

// ALL-LABEL: @test_vqrshrun_n_s64(
uint32x2_t test_vqrshrun_n_s64(int64x2_t a) {
  // CIR:   cir.call_llvm_intrinsic "aarch64.neon.sqrshrun"

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM:      [[BC1:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM:      [[BC2:%.*]] = bitcast <16 x i8> [[BC1]] to <2 x i64>
  // LLVM:      [[VQRSHRUN_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrshrun.v2i32(<2 x i64> [[BC2]], i32 19)
  // LLVM:      ret <2 x i32> [[VQRSHRUN_N1]]
  return vqrshrun_n_s64(a, 19);
}

//ALL-LABEL:  @test_vqrshrund_n_s64(
uint32_t test_vqrshrund_n_s64(int64_t a) {
  //CIR:  cir.call_llvm_intrinsic "aarch64.neon.sqrshrun"

  // LLVM-SAME: i64 {{.*}} [[A:%.*]])
  // LLVM:   [[VQRSHRUND_N_S64:%.*]] = call i32 @llvm.aarch64.neon.sqrshrun.i32(i64 [[A]], i32 32)
  // LLVM:  ret i32 [[VQRSHRUND_N_S64]]
  return (uint32_t)vqrshrund_n_s64(a, 32);
}

// ALL-LABEL: @test_vqrshrn_n_s16(
int8x8_t test_vqrshrn_n_s16(int16x8_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshrn"

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM:      [[BC1:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM:      [[BC2:%.*]] = bitcast <16 x i8> [[BC1]] to <8 x i16>
  // LLVM:      [[VQRSHRN_N1:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqrshrn.v8i8(<8 x i16> [[BC2]], i32 3)
  // LLVM:      ret <8 x i8> [[VQRSHRN_N1]]
  return vqrshrn_n_s16(a, 3);
}

// ALL-LABEL: @test_vqrshrn_n_s32(
int16x4_t test_vqrshrn_n_s32(int32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshrn"

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM:      [[BC1:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM:      [[BC2:%.*]] = bitcast <16 x i8> [[BC1]] to <4 x i32>
  // LLVM:      [[VQRSHRN_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrshrn.v4i16(<4 x i32> [[BC2]], i32 9)
  // LLVM:      ret <4 x i16> [[VQRSHRN_N1]]
  return vqrshrn_n_s32(a, 9);
}

// ALL-LABEL: @test_vqrshrn_n_s64(
int32x2_t test_vqrshrn_n_s64(int64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshrn"

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM:      [[BC1:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM:      [[BC2:%.*]] = bitcast <16 x i8> [[BC1]] to <2 x i64>
  // LLVM:      [[VQRSHRN_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrshrn.v2i32(<2 x i64> [[BC2]], i32 19)
  // LLVM:      ret <2 x i32> [[VQRSHRN_N1]]
  return vqrshrn_n_s64(a, 19);
}

// ALL-LABEL: @test_vqrshrun_high_n_s16(
uint8x16_t test_vqrshrun_high_n_s16(uint8x8_t a, int16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshrun"

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}}  [[B:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM:      [[VQRSHRUN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM:      [[VQRSHRUN_N3:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqrshrun.v8i8(<8 x i16> [[VQRSHRUN_N]], i32 3)
  // LLVM:      [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VQRSHRUN_N3]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM:      ret <16 x i8> [[SHUFFLE_I]]
  return vqrshrun_high_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vqrshrun_high_n_s32(
uint16x8_t test_vqrshrun_high_n_s32(uint16x4_t a, int32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshrun"

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}}  [[B:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM:      [[VQRSHRUN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM:      [[VQRSHRUN_N3:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrshrun.v4i16(<4 x i32> [[VQRSHRUN_N]], i32 9)
  // LLVM:      [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VQRSHRUN_N3]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM:      ret <8 x i16> [[SHUFFLE_I]]
  return vqrshrun_high_n_s32(a, b, 9);
}

// ALL-LABEL: @test_vqrshrun_high_n_s64(
uint32x4_t test_vqrshrun_high_n_s64(uint32x2_t a, int64x2_t b) {
  // CIR:    cir.call_llvm_intrinsic "aarch64.neon.sqrshrun"

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM:      [[VQRSHRUN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM:      [[VQRSHRUN_N3:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrshrun.v2i32(<2 x i64> [[VQRSHRUN_N]], i32 19)
  // LLVM:      [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VQRSHRUN_N3]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM:      ret <4 x i32> [[SHUFFLE_I]]
  return vqrshrun_high_n_s64(a, b, 19);
}

// ALL-LABEL: @test_vqrshrn_n_u16(
uint8x8_t test_vqrshrn_n_u16(uint16x8_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshrn"

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM:      [[VQRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM:      [[VQRSHRN_N1:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqrshrn.v8i8(<8 x i16> [[VQRSHRN_N]], i32 3)
  // LLVM:      ret <8 x i8> [[VQRSHRN_N1]]
  return vqrshrn_n_u16(a, 3);
}

// ALL-LABEL: @test_vqrshrn_n_u32(
uint16x4_t test_vqrshrn_n_u32(uint32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshrn"

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM:      [[VQRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM:      [[VQRSHRN_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqrshrn.v4i16(<4 x i32> [[VQRSHRN_N]], i32 9)
  // LLVM:      ret <4 x i16> [[VQRSHRN_N1]]
  return vqrshrn_n_u32(a, 9);
}

// ALL-LABEL: @test_vqrshrn_n_u64(
uint32x2_t test_vqrshrn_n_u64(uint64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshrn"

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM:      [[VQRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM:      [[VQRSHRN_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.uqrshrn.v2i32(<2 x i64> [[VQRSHRN_N]], i32 19)
  // LLVM:      ret <2 x i32> [[VQRSHRN_N1]]
  return vqrshrn_n_u64(a, 19);
}

// ALL-LABEL: @test_vqrshrnd_n_s64(
int32_t test_vqrshrnd_n_s64(int64_t a) {
  // CIR:    cir.call_llvm_intrinsic "aarch64.neon.sqrshrn"

  // LLVM-SAME: i64 noundef [[A:%.*]])
  // LLVM:      [[VQRSHRND_N_S64:%.*]] = call i32 @llvm.aarch64.neon.sqrshrn.i32(i64 [[A]], i32 32)
  // LLVM:      ret i32 [[VQRSHRND_N_S64]]
  return (int32_t)vqrshrnd_n_s64(a, 32);
}

// ALL-LABEL: @test_vqrshrnd_n_u64(
uint32_t test_vqrshrnd_n_u64(uint64_t a) {
  // CIR:    cir.call_llvm_intrinsic "aarch64.neon.uqrshrn"

  // LLVM-SAME: i64 noundef [[A:%.*]])
  // LLVM:      [[VQRSHRND_N_U64:%.*]] = call i32 @llvm.aarch64.neon.uqrshrn.i32(i64 [[A]], i32 32)
  // LLVM:      ret i32 [[VQRSHRND_N_U64]]
  return (uint32_t)vqrshrnd_n_u64(a, 32);
}

// ALL-LABEL: @test_vqrshrn_high_n_s16(
int8x16_t test_vqrshrn_high_n_s16(int8x8_t a, int16x8_t b) {
  // CIR:    cir.call_llvm_intrinsic "aarch64.neon.sqrshrn"

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}}  [[B:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM:      [[VQRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM:      [[VQRSHRN_N3:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqrshrn.v8i8(<8 x i16> [[VQRSHRN_N]], i32 3)
  // LLVM:      [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VQRSHRN_N3]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM:      ret <16 x i8> [[SHUFFLE_I]]
  return vqrshrn_high_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vqrshrn_high_n_s32(
int16x8_t test_vqrshrn_high_n_s32(int16x4_t a, int32x4_t b) {
  // CIR:    cir.call_llvm_intrinsic "aarch64.neon.sqrshrn"

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}}  [[B:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM:      [[VQRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM:      [[VQRSHRN_N3:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrshrn.v4i16(<4 x i32> [[VQRSHRN_N]], i32 9)
  // LLVM:      [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VQRSHRN_N3]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM:      ret <8 x i16> [[SHUFFLE_I]]
  return vqrshrn_high_n_s32(a, b, 9);
}

// ALL-LABEL:  @test_vqrshrn_high_n_s64(
int32x4_t test_vqrshrn_high_n_s64(int32x2_t a, int64x2_t b) {
  // CIR:  cir.call_llvm_intrinsic "aarch64.neon.sqrshrn"

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}}  [[B:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM:      [[VQRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM:      [[VQRSHRN_N3:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrshrn.v2i32(<2 x i64> [[VQRSHRN_N]], i32 19)
  // LLVM:      [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VQRSHRN_N3]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM:      ret <4 x i32> [[SHUFFLE_I]]
  return vqrshrn_high_n_s64(a, b, 19);
}

// ALL-LABEL:  @test_vqrshrn_high_n_u16(
uint8x16_t test_vqrshrn_high_n_u16(uint8x8_t a, uint16x8_t b) {
  // CIR:    cir.call_llvm_intrinsic "aarch64.neon.uqrshrn"

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}}  [[B:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM:      [[VQRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM:      [[VQRSHRN_N3:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqrshrn.v8i8(<8 x i16> [[VQRSHRN_N]], i32 3)
  // LLVM:      [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VQRSHRN_N3]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM:      ret <16 x i8> [[SHUFFLE_I]]
  return vqrshrn_high_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vqrshrn_high_n_u32(
uint16x8_t test_vqrshrn_high_n_u32(uint16x4_t a, uint32x4_t b) {
  // CIR:   cir.call_llvm_intrinsic "aarch64.neon.uqrshrn"

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}}  [[B:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM:      [[VQRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM:      [[VQRSHRN_N3:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqrshrn.v4i16(<4 x i32> [[VQRSHRN_N]], i32 9)
  // LLVM:      [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VQRSHRN_N3]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM:      ret <8 x i16> [[SHUFFLE_I]]
  return vqrshrn_high_n_u32(a, b, 9);
}

// ALL-LABEL: @test_vqrshrn_high_n_u64(
uint32x4_t test_vqrshrn_high_n_u64(uint32x2_t a, uint64x2_t b) {
  // CIR:    cir.call_llvm_intrinsic "aarch64.neon.uqrshrn"

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}}  [[B:%.*]])
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM:      [[VQRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM:      [[VQRSHRN_N3:%.*]] = call <2 x i32> @llvm.aarch64.neon.uqrshrn.v2i32(<2 x i64> [[VQRSHRN_N]], i32 19)
  // LLVM:      [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VQRSHRN_N3]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM:      ret <4 x i32> [[SHUFFLE_I]]
  return vqrshrn_high_n_u64(a, b, 19);
}

//===------------------------------------------------------===//
// 2.1.1.13.3 Maximum across vector
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vmaxv_s8(
int8_t test_vmaxv_s8(int8x8_t a) {
// CIR: {{%.*}} = cir.call @vmaxv_s8({{%.*}}) : (!cir.vector<8 x !s8i> {{.*}}) -> !s8i
// CIR-LABEL: cir.func{{.*}}@vmaxv_s8(

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXV_S8_I:%.*]] = call i8 @llvm.vector.reduce.smax.v8i8(<8 x i8> [[A]])
// LLVM:      ret i8 [[VMAXV_S8_I]]
  return vmaxv_s8(a);
}

// LLVM-LABEL: @test_vmaxvq_s8(
int8_t test_vmaxvq_s8(int8x16_t a) {
// CIR: {{%.*}} = cir.call @vmaxvq_s8({{%.*}}) : (!cir.vector<16 x !s8i> {{.*}}) -> !s8i
// CIR-LABEL: cir.func{{.*}}@vmaxvq_s8(

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXVQ_S8_I:%.*]] = call i8 @llvm.vector.reduce.smax.v16i8(<16 x i8> [[A]])
// LLVM:      ret i8 [[VMAXVQ_S8_I]]
  return vmaxvq_s8(a);
}

// LLVM-LABEL: @test_vmaxv_s16(
int16_t test_vmaxv_s16(int16x4_t a) {
// CIR: {{%.*}} = cir.call @vmaxv_s16({{%.*}}) : (!cir.vector<4 x !s16i> {{.*}}) -> !s16i
// CIR-LABEL: cir.func{{.*}}@vmaxv_s16(

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXV_S16_I:%.*]] = call i16 @llvm.vector.reduce.smax.v4i16(<4 x i16> [[A]])
// LLVM:      ret i16 [[VMAXV_S16_I]]
  return vmaxv_s16(a);
}

// LLVM-LABEL: @test_vmaxvq_s16(
int16_t test_vmaxvq_s16(int16x8_t a) {
// CIR: {{%.*}} = cir.call @vmaxvq_s16({{%.*}}) : (!cir.vector<8 x !s16i> {{.*}}) -> !s16i
// CIR-LABEL: cir.func{{.*}}@vmaxvq_s16(

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXVQ_S16_I:%.*]] = call i16 @llvm.vector.reduce.smax.v8i16(<8 x i16> [[A]])
// LLVM:      ret i16 [[VMAXVQ_S16_I]]
  return vmaxvq_s16(a);
}

//LLVM-LABEL: @test_vmaxv_s32
//CIR-LABEL : @vmaxv_s32
int32_t test_vmaxv_s32(int32x2_t a) {
// CIR:   {{%.*}} = cir.call_llvm_intrinsic "vector.reduce.smax" {{%.*}}

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXV_S32_I:%.*]] = call i32 @llvm.vector.reduce.smax.v2i32(<2 x i32> [[A]])
// LLVM:      ret i32 [[VMAXV_S32_I]]
  return vmaxv_s32(a);
}

// LLVM-LABEL: @test_vmaxvq_s32(
int32_t test_vmaxvq_s32(int32x4_t a) {
// CIR: {{%.*}} = cir.call @vmaxvq_s32({{%.*}}) : (!cir.vector<4 x !s32i> {{.*}}) -> !s32i
// CIR-LABEL: cir.func{{.*}}@vmaxvq_s32(

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXVQ_S32_I:%.*]] = call i32 @llvm.vector.reduce.smax.v4i32(<4 x i32> [[A]])
// LLVM:      ret i32 [[VMAXVQ_S32_I]]
  return vmaxvq_s32(a);
}

// LLVM-LABEL: @test_vmaxv_u8(
uint8_t test_vmaxv_u8(uint8x8_t a) {
// CIR: {{%.*}} = cir.call @vmaxv_u8({{%.*}}) : (!cir.vector<8 x !u8i> {{.*}}) -> !u8i
// CIR-LABEL: cir.func{{.*}}@vmaxv_u8(

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXV_U8_I:%.*]] = call i8 @llvm.vector.reduce.umax.v8i8(<8 x i8> [[A]])
// LLVM:      ret i8 [[VMAXV_U8_I]]
  return vmaxv_u8(a);
}

// LLVM-LABEL: @test_vmaxvq_u8(
uint8_t test_vmaxvq_u8(uint8x16_t a) {
// CIR: {{%.*}} = cir.call @vmaxvq_u8({{%.*}}) : (!cir.vector<16 x !u8i> {{.*}}) -> !u8i
// CIR-LABEL: cir.func{{.*}}@vmaxvq_u8(

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXVQ_U8_I:%.*]] = call i8 @llvm.vector.reduce.umax.v16i8(<16 x i8> [[A]])
// LLVM:      ret i8 [[VMAXVQ_U8_I]]
  return vmaxvq_u8(a);
}

// LLVM-LABEL: @test_vmaxv_u16(
uint16_t test_vmaxv_u16(uint16x4_t a) {
// CIR: {{%.*}} = cir.call @vmaxv_u16({{%.*}}) : (!cir.vector<4 x !u16i> {{.*}}) -> !u16i
// CIR-LABEL: cir.func{{.*}}@vmaxv_u16(

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXV_U16_I:%.*]] = call i16 @llvm.vector.reduce.umax.v4i16(<4 x i16> [[A]])
// LLVM:      ret i16 [[VMAXV_U16_I]]
  return vmaxv_u16(a);
}

// LLVM-LABEL: @test_vmaxvq_u16(
uint16_t test_vmaxvq_u16(uint16x8_t a) {
// CIR: {{%.*}} = cir.call @vmaxvq_u16({{%.*}}) : (!cir.vector<8 x !u16i> {{.*}}) -> !u16i
// CIR-LABEL: cir.func{{.*}}@vmaxvq_u16(

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXVQ_U16_I:%.*]] = call i16 @llvm.vector.reduce.umax.v8i16(<8 x i16> [[A]])
// LLVM:      ret i16 [[VMAXVQ_U16_I]]
  return vmaxvq_u16(a);
}

//LLVM-LABEL: @test_vmaxv_u32(
//CIR-LABEL : @vmaxv_u32(
uint32_t test_vmaxv_u32(uint32x2_t a) {
// CIR:   {{%.*}} = cir.call_llvm_intrinsic "vector.reduce.umax" {{%.*}}

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXV_U32_I:%.*]] = call i32 @llvm.vector.reduce.umax.v2i32(<2 x i32> [[A]])
// LLVM:      ret i32 [[VMAXV_U32_I]]
  return vmaxv_u32(a);
}

// LLVM-LABEL: @test_vmaxvq_u32(
uint32_t test_vmaxvq_u32(uint32x4_t a) {
// CIR: {{%.*}} = cir.call @vmaxvq_u32({{%.*}}) : (!cir.vector<4 x !u32i> {{.*}}) -> !u32i
// CIR-LABEL: cir.func{{.*}}@vmaxvq_u32(

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXVQ_U32_I:%.*]] = call i32 @llvm.vector.reduce.umax.v4i32(<4 x i32> [[A]])
// LLVM:      ret i32 [[VMAXVQ_U32_I]]
  return vmaxvq_u32(a);
}

//LLVM-LABEL: @test_vmaxv_f32
//CIR-LABEL : @vmaxv_f32
float32_t test_vmaxv_f32(float32x2_t a) {
// CIR:   {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.fmaxv" {{%.*}}

// LLVM-SAME: <2 x float> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXV_F32_I:%.*]] = call float @llvm.aarch64.neon.fmaxv.f32.v2f32(<2 x float> [[A]])
// LLVM:      ret float [[VMAXV_F32_I]]
  return vmaxv_f32(a);
}

// LLVM-LABEL: @test_vmaxvq_f32(
// CIR-LABEL: @vmaxvq_f32(
float32_t test_vmaxvq_f32(float32x4_t a) {
// CIR:   {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.fmaxv" {{%.*}}

// LLVM-SAME: <4 x float> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXVQ_F32_I:%.*]] = call float @llvm.aarch64.neon.fmaxv.f32.v4f32(<4 x float> [[A]])
// LLVM:      ret float [[VMAXVQ_F32_I]]
  return vmaxvq_f32(a);
}

//LLVM-LABEL: @test_vmaxvq_f64(
//CIR-LABEL : @vmaxvq_f64(
float64_t test_vmaxvq_f64(float64x2_t a) {
// CIR:   {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.fmaxv" {{%.*}}

// LLVM-SAME: <2 x double> {{.*}}[[A:%.*]])
// LLVM:      [[VMAXVQ_F64_I:%.*]] = call double @llvm.aarch64.neon.fmaxv.f64.v2f64(<2 x double> [[A]])
// LLVM:      ret double [[VMAXVQ_F64_I]]
  return vmaxvq_f64(a);
}

//===------------------------------------------------------===//
// 2.1.3.1.2 Vector Saturating Shift Left
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-saturating-shift-left
//===------------------------------------------------------===//

// ALL-LABEL: @test_vqshlud_n_s64(
int64_t test_vqshlud_n_s64(int64_t a) {
// CIR:   [[CONST:%.*]] = cir.const #cir.int<63> : !s64i
// CIR:   {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[CONST]] : (!s64i, !s64i) -> !s64i

// LLVM-SAME: i64 {{.*}}[[A:%.*]])
// LLVM:      [[VQSHLU_N:%.*]] = call i64 @llvm.aarch64.neon.sqshlu.i64(i64 [[A]], i64 63)
// LLVM:      ret i64 [[VQSHLU_N]]
  return (int64_t)vqshlud_n_s64(a, 63);
}

// ALL-LABEL: @test_vqshld_n_u64(
uint64_t test_vqshld_n_u64(uint64_t a) {
// CIR:   [[CONST:%.*]] = cir.const #cir.int<63> : !s64i
// CIR:   [[CAST:%.*]] = cir.cast bitcast [[CONST]] : !s64i -> !u64i
// CIR:   {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[CAST]] : (!u64i, !u64i) -> !u64i

// LLVM-SAME: i64 {{.*}}[[A:%.*]])
// LLVM:      [[VQSHLD_N_U64:%.*]] = call i64 @llvm.aarch64.neon.uqshl.i64(i64 [[A]], i64 63)
// LLVM:      ret i64 [[VQSHLD_N_U64]]
  return vqshld_n_u64(a, 63);
}

// ALL-LABEL: @test_vqshld_n_s64(
int64_t test_vqshld_n_s64(int64_t a) {
// CIR:   [[CONST:%.*]] = cir.const #cir.int<63> : !s64i
// CIR:   {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[CONST]] : (!s64i, !s64i) -> !s64i

// LLVM-SAME: i64 {{.*}}[[A:%.*]])
// LLVM:      [[VQSHL_N:%.*]] = call i64 @llvm.aarch64.neon.sqshl.i64(i64 [[A]], i64 63)
// LLVM:      ret i64 [[VQSHL_N]]
  return (int64_t)vqshld_n_s64(a, 63);
}

// LLVM-LABEL: @test_vqshl_s8(
// CIR-LABEL: @vqshl_s8(
int8x8_t test_vqshl_s8(int8x8_t a, int8x8_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]], <8 x i8> {{.*}}[[B:%.*]])
// LLVM: [[VQSHL_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshl.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM: ret <8 x i8> [[VQSHL_V_I]]
  return vqshl_s8(a, b);
}

// LLVM-LABEL: @test_vqshl_s16(
// CIR-LABEL: @vqshl_s16(
int16x4_t test_vqshl_s16(int16x4_t a, int16x4_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]], <4 x i16> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM: [[VQSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM: [[VQSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM: [[VQSHL_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshl.v4i16(<4 x i16> [[VQSHL_V_I]], <4 x i16> [[VQSHL_V1_I]])
// LLVM: [[VQSHL_V3_I:%.*]] = bitcast <4 x i16> [[VQSHL_V2_I]] to <8 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQSHL_V3_I]] to <4 x i16>
// LLVM: ret <4 x i16> [[TMP2]]
  return vqshl_s16(a, b);
}

// LLVM-LABEL: @test_vqshl_s32(
// CIR-LABEL: @vqshl_s32(
int32x2_t test_vqshl_s32(int32x2_t a, int32x2_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]], <2 x i32> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM: [[VQSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM: [[VQSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM: [[VQSHL_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqshl.v2i32(<2 x i32> [[VQSHL_V_I]], <2 x i32> [[VQSHL_V1_I]])
// LLVM: [[VQSHL_V3_I:%.*]] = bitcast <2 x i32> [[VQSHL_V2_I]] to <8 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQSHL_V3_I]] to <2 x i32>
// LLVM: ret <2 x i32> [[TMP2]]
  return vqshl_s32(a, b);
}

// LLVM-LABEL: @test_vqshl_s64(
// CIR-LABEL: @vqshl_s64(
int64x1_t test_vqshl_s64(int64x1_t a, int64x1_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]], <1 x i64> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM: [[VQSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VQSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM: [[VQSHL_V2_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.sqshl.v1i64(<1 x i64> [[VQSHL_V_I]], <1 x i64> [[VQSHL_V1_I]])
// LLVM: [[VQSHL_V3_I:%.*]] = bitcast <1 x i64> [[VQSHL_V2_I]] to <8 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQSHL_V3_I]] to i64
// LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP2]], i64 0
// LLVM: ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vqshl_s64(a, b);
}

// LLVM-LABEL: @test_vqshl_u8(
// CIR-LABEL: @vqshl_u8(
uint8x8_t test_vqshl_u8(uint8x8_t a, int8x8_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]], <8 x i8> {{.*}}[[B:%.*]])
// LLVM: [[VQSHL_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqshl.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM: ret <8 x i8> [[VQSHL_V_I]]
  return vqshl_u8(a, b);
}

// LLVM-LABEL: @test_vqshl_u16(
// CIR-LABEL: @vqshl_u16(
uint16x4_t test_vqshl_u16(uint16x4_t a, int16x4_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]], <4 x i16> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM: [[VQSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM: [[VQSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM: [[VQSHL_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqshl.v4i16(<4 x i16> [[VQSHL_V_I]], <4 x i16> [[VQSHL_V1_I]])
// LLVM: [[VQSHL_V3_I:%.*]] = bitcast <4 x i16> [[VQSHL_V2_I]] to <8 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQSHL_V3_I]] to <4 x i16>
// LLVM: ret <4 x i16> [[TMP2]]
  return vqshl_u16(a, b);
}

// LLVM-LABEL: @test_vqshl_u32(
// CIR-LABEL: @vqshl_u32(
uint32x2_t test_vqshl_u32(uint32x2_t a, int32x2_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]], <2 x i32> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM: [[VQSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM: [[VQSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM: [[VQSHL_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.uqshl.v2i32(<2 x i32> [[VQSHL_V_I]], <2 x i32> [[VQSHL_V1_I]])
// LLVM: [[VQSHL_V3_I:%.*]] = bitcast <2 x i32> [[VQSHL_V2_I]] to <8 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQSHL_V3_I]] to <2 x i32>
// LLVM: ret <2 x i32> [[TMP2]]
  return vqshl_u32(a, b);
}

// LLVM-LABEL: @test_vqshl_u64(
// CIR-LABEL: @vqshl_u64(
uint64x1_t test_vqshl_u64(uint64x1_t a, int64x1_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<1 x !u64i>, !cir.vector<1 x !u64i>) -> !cir.vector<1 x !u64i>

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]], <1 x i64> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM: [[VQSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VQSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM: [[VQSHL_V2_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.uqshl.v1i64(<1 x i64> [[VQSHL_V_I]], <1 x i64> [[VQSHL_V1_I]])
// LLVM: [[VQSHL_V3_I:%.*]] = bitcast <1 x i64> [[VQSHL_V2_I]] to <8 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQSHL_V3_I]] to i64
// LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP2]], i64 0
// LLVM: ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vqshl_u64(a, b);
}

// LLVM-LABEL: @test_vqshlq_s8(
// CIR-LABEL: @vqshlq_s8(
int8x16_t test_vqshlq_s8(int8x16_t a, int8x16_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]], <16 x i8> {{.*}}[[B:%.*]])
// LLVM: [[VQSHLQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.sqshl.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
// LLVM: ret <16 x i8> [[VQSHLQ_V_I]]
  return vqshlq_s8(a, b);
}

// LLVM-LABEL: @test_vqshlq_s16(
// CIR-LABEL: @vqshlq_s16(
int16x8_t test_vqshlq_s16(int16x8_t a, int16x8_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]], <8 x i16> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM: [[VQSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VQSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM: [[VQSHLQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqshl.v8i16(<8 x i16> [[VQSHLQ_V_I]], <8 x i16> [[VQSHLQ_V1_I]])
// LLVM: [[VQSHLQ_V3_I:%.*]] = bitcast <8 x i16> [[VQSHLQ_V2_I]] to <16 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQSHLQ_V3_I]] to <8 x i16>
// LLVM: ret <8 x i16> [[TMP2]]
  return vqshlq_s16(a, b);
}

// LLVM-LABEL: @test_vqshlq_s32(
// CIR-LABEL: @vqshlq_s32(
int32x4_t test_vqshlq_s32(int32x4_t a, int32x4_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]], <4 x i32> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM: [[VQSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM: [[VQSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM: [[VQSHLQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqshl.v4i32(<4 x i32> [[VQSHLQ_V_I]], <4 x i32> [[VQSHLQ_V1_I]])
// LLVM: [[VQSHLQ_V3_I:%.*]] = bitcast <4 x i32> [[VQSHLQ_V2_I]] to <16 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQSHLQ_V3_I]] to <4 x i32>
// LLVM: ret <4 x i32> [[TMP2]]
  return vqshlq_s32(a, b);
}

// LLVM-LABEL: @test_vqshlq_s64(
// CIR-LABEL: @vqshlq_s64(
int64x2_t test_vqshlq_s64(int64x2_t a, int64x2_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]], <2 x i64> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM: [[VQSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VQSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM: [[VQSHLQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.sqshl.v2i64(<2 x i64> [[VQSHLQ_V_I]], <2 x i64> [[VQSHLQ_V1_I]])
// LLVM: [[VQSHLQ_V3_I:%.*]] = bitcast <2 x i64> [[VQSHLQ_V2_I]] to <16 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQSHLQ_V3_I]] to <2 x i64>
// LLVM: ret <2 x i64> [[TMP2]]
  return vqshlq_s64(a, b);
}

// LLVM-LABEL: @test_vqshlq_u8(
// CIR-LABEL: @vqshlq_u8(
uint8x16_t test_vqshlq_u8(uint8x16_t a, int8x16_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]], <16 x i8> {{.*}}[[B:%.*]])
// LLVM: [[VQSHLQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.uqshl.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
// LLVM: ret <16 x i8> [[VQSHLQ_V_I]]
  return vqshlq_u8(a, b);
}

// LLVM-LABEL: @test_vqshlq_u16(
// CIR-LABEL: @vqshlq_u16(
uint16x8_t test_vqshlq_u16(uint16x8_t a, int16x8_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]], <8 x i16> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM: [[VQSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VQSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM: [[VQSHLQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.uqshl.v8i16(<8 x i16> [[VQSHLQ_V_I]], <8 x i16> [[VQSHLQ_V1_I]])
// LLVM: [[VQSHLQ_V3_I:%.*]] = bitcast <8 x i16> [[VQSHLQ_V2_I]] to <16 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQSHLQ_V3_I]] to <8 x i16>
// LLVM: ret <8 x i16> [[TMP2]]
  return vqshlq_u16(a, b);
}

// LLVM-LABEL: @test_vqshlq_u32(
// CIR-LABEL: @vqshlq_u32(
uint32x4_t test_vqshlq_u32(uint32x4_t a, int32x4_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]], <4 x i32> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM: [[VQSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM: [[VQSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM: [[VQSHLQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.uqshl.v4i32(<4 x i32> [[VQSHLQ_V_I]], <4 x i32> [[VQSHLQ_V1_I]])
// LLVM: [[VQSHLQ_V3_I:%.*]] = bitcast <4 x i32> [[VQSHLQ_V2_I]] to <16 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQSHLQ_V3_I]] to <4 x i32>
// LLVM: ret <4 x i32> [[TMP2]]
  return vqshlq_u32(a, b);
}

// LLVM-LABEL: @test_vqshlq_u64(
// CIR-LABEL: @vqshlq_u64(
uint64x2_t test_vqshlq_u64(uint64x2_t a, int64x2_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<2 x !u64i>, !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]], <2 x i64> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM: [[VQSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VQSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM: [[VQSHLQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.uqshl.v2i64(<2 x i64> [[VQSHLQ_V_I]], <2 x i64> [[VQSHLQ_V1_I]])
// LLVM: [[VQSHLQ_V3_I:%.*]] = bitcast <2 x i64> [[VQSHLQ_V2_I]] to <16 x i8>
// LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQSHLQ_V3_I]] to <2 x i64>
// LLVM: ret <2 x i64> [[TMP2]]
  return vqshlq_u64(a, b);
}

// LLVM-LABEL: @test_vqshlb_s8(
// CIR-LABEL: @vqshlb_s8(
int8_t test_vqshlb_s8(int8_t a, int8_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: i8 {{.*}}[[A:%.*]], i8 {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <8 x i8> poison, i8 [[A]], i64 0
// LLVM: [[TMP1:%.*]] = insertelement <8 x i8> poison, i8 [[B]], i64 0
// LLVM: [[VQSHLB_S8_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshl.v8i8(<8 x i8> [[TMP0]], <8 x i8> [[TMP1]])
// LLVM: [[TMP2:%.*]] = extractelement <8 x i8> [[VQSHLB_S8_I]], i64 0
// LLVM: ret i8 [[TMP2]]
  return vqshlb_s8(a, b);
}

// LLVM-LABEL: @test_vqshlh_s16(
// CIR-LABEL: @vqshlh_s16(
int16_t test_vqshlh_s16(int16_t a, int16_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: i16 {{.*}}[[A:%.*]], i16 {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
// LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[B]], i64 0
// LLVM: [[VQSHLH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshl.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
// LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQSHLH_S16_I]], i64 0
// LLVM: ret i16 [[TMP2]]
  return vqshlh_s16(a, b);
}

// LLVM-LABEL: @test_vqshls_s32(
// CIR-LABEL: @vqshls_s32(
int32_t test_vqshls_s32(int32_t a, int32_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!s32i, !s32i) -> !s32i

// LLVM-SAME: i32 {{.*}}[[A:%.*]], i32 {{.*}}[[B:%.*]])
// LLVM: [[VQSHLS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqshl.i32(i32 [[A]], i32 [[B]])
// LLVM: ret i32 [[VQSHLS_S32_I]]
  return vqshls_s32(a, b);
}

// LLVM-LABEL: @test_vqshld_s64(
// CIR-LABEL: @vqshld_s64(
int64_t test_vqshld_s64(int64_t a, int64_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, {{%.*}} : (!s64i, !s64i) -> !s64i

// LLVM-SAME: i64 {{.*}}[[A:%.*]], i64 {{.*}}[[B:%.*]])
// LLVM: [[VQSHLD_S64_I:%.*]] = call i64 @llvm.aarch64.neon.sqshl.i64(i64 [[A]], i64 [[B]])
// LLVM: ret i64 [[VQSHLD_S64_I]]
  return vqshld_s64(a, b);
}

// LLVM-LABEL: @test_vqshlb_u8(
// CIR-LABEL: @vqshlb_u8(
uint8_t test_vqshlb_u8(uint8_t a, int8_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: i8 {{.*}}[[A:%.*]], i8 {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <8 x i8> poison, i8 [[A]], i64 0
// LLVM: [[TMP1:%.*]] = insertelement <8 x i8> poison, i8 [[B]], i64 0
// LLVM: [[VQSHLB_U8_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqshl.v8i8(<8 x i8> [[TMP0]], <8 x i8> [[TMP1]])
// LLVM: [[TMP2:%.*]] = extractelement <8 x i8> [[VQSHLB_U8_I]], i64 0
// LLVM: ret i8 [[TMP2]]
  return vqshlb_u8(a, b);
}

// LLVM-LABEL: @test_vqshlh_u16(
// CIR-LABEL: @vqshlh_u16(
uint16_t test_vqshlh_u16(uint16_t a, int16_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: i16 {{.*}}[[A:%.*]], i16 {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
// LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[B]], i64 0
// LLVM: [[VQSHLH_U16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqshl.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
// LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQSHLH_U16_I]], i64 0
// LLVM: ret i16 [[TMP2]]
  return vqshlh_u16(a, b);
}

// LLVM-LABEL: @test_vqshls_u32(
// CIR-LABEL: @vqshls_u32(
uint32_t test_vqshls_u32(uint32_t a, int32_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!u32i, !s32i) -> !u32i

// LLVM-SAME: i32 {{.*}}[[A:%.*]], i32 {{.*}}[[B:%.*]])
// LLVM: [[VQSHLS_U32_I:%.*]] = call i32 @llvm.aarch64.neon.uqshl.i32(i32 [[A]], i32 [[B]])
// LLVM: ret i32 [[VQSHLS_U32_I]]
  return vqshls_u32(a, b);
}

// LLVM-LABEL: @test_vqshld_u64(
// CIR-LABEL: @vqshld_u64(
uint64_t test_vqshld_u64(uint64_t a, int64_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, {{%.*}} : (!u64i, !s64i) -> !u64i

// LLVM-SAME: i64 {{.*}}[[A:%.*]], i64 {{.*}}[[B:%.*]])
// LLVM: [[VQSHLD_U64_I:%.*]] = call i64 @llvm.aarch64.neon.uqshl.i64(i64 [[A]], i64 [[B]])
// LLVM: ret i64 [[VQSHLD_U64_I]]
  return vqshld_u64(a, b);
}

// ALL-LABEL: @test_vqshlu_n_s8(
uint8x8_t test_vqshlu_n_s8(int8x8_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<3> : !u8i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u8i, !cir.vector<8 x !u8i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]])
// LLVM: [[VQSHLU_N:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshlu.v8i8(<8 x i8> [[A]], <8 x i8> splat (i8 3))
// LLVM: ret <8 x i8> [[VQSHLU_N]]
  return vqshlu_n_s8(a, 3);
}

// ALL-LABEL: @test_vqshlu_n_s16(
uint16x4_t test_vqshlu_n_s16(int16x4_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<3> : !u16i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u16i, !cir.vector<4 x !u16i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM: [[VQSHLU_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM: [[VQSHLU_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshlu.v4i16(<4 x i16> [[VQSHLU_N]], <4 x i16> splat (i16 3))
// LLVM: ret <4 x i16> [[VQSHLU_N1]]
  return vqshlu_n_s16(a, 3);
}

// ALL-LABEL: @test_vqshlu_n_s32(
uint32x2_t test_vqshlu_n_s32(int32x2_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<3> : !u32i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u32i, !cir.vector<2 x !u32i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM: [[VQSHLU_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM: [[VQSHLU_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqshlu.v2i32(<2 x i32> [[VQSHLU_N]], <2 x i32> splat (i32 3))
// LLVM: ret <2 x i32> [[VQSHLU_N1]]
  return vqshlu_n_s32(a, 3);
}

// ALL-LABEL: @test_vqshluq_n_s8(
uint8x16_t test_vqshluq_n_s8(int8x16_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<3> : !u8i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u8i, !cir.vector<16 x !u8i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]])
// LLVM: [[VQSHLU_N:%.*]] = call <16 x i8> @llvm.aarch64.neon.sqshlu.v16i8(<16 x i8> [[A]], <16 x i8> splat (i8 3))
// LLVM: ret <16 x i8> [[VQSHLU_N]]
  return vqshluq_n_s8(a, 3);
}

// ALL-LABEL: @test_vqshluq_n_s16(
uint16x8_t test_vqshluq_n_s16(int16x8_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<3> : !u16i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u16i, !cir.vector<8 x !u16i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[VQSHLU_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VQSHLU_N1:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqshlu.v8i16(<8 x i16> [[VQSHLU_N]], <8 x i16> splat (i16 3))
// LLVM: ret <8 x i16> [[VQSHLU_N1]]
  return vqshluq_n_s16(a, 3);
}

// ALL-LABEL: @test_vqshluq_n_s32(
uint32x4_t test_vqshluq_n_s32(int32x4_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<3> : !u32i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u32i, !cir.vector<4 x !u32i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM: [[VQSHLU_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM: [[VQSHLU_N1:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqshlu.v4i32(<4 x i32> [[VQSHLU_N]], <4 x i32> splat (i32 3))
// LLVM: ret <4 x i32> [[VQSHLU_N1]]
  return vqshluq_n_s32(a, 3);
}

// ALL-LABEL: @test_vqshluq_n_s64(
uint64x2_t test_vqshluq_n_s64(int64x2_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<3> : !u64i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u64i, !cir.vector<2 x !u64i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<2 x !u64i>, !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[VQSHLU_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VQSHLU_N1:%.*]] = call <2 x i64> @llvm.aarch64.neon.sqshlu.v2i64(<2 x i64> [[VQSHLU_N]], <2 x i64> splat (i64 3))
// LLVM: ret <2 x i64> [[VQSHLU_N1]]
  return vqshluq_n_s64(a, 3);
}

// ALL-LABEL: @test_vqshlb_n_s8(
int8_t test_vqshlb_n_s8(int8_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<7> : !s8i
// CIR: [[AMT:%.*]] = cir.vec.insert [[IMM]], {{.*}} : !cir.vector<8 x !s8i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: i8 {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <8 x i8> poison, i8 [[A]], i64 0
// LLVM: [[VQSHLB_N_S8:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshl.v8i8(<8 x i8> [[TMP0]], <8 x i8> <i8 7, i8 poison, i8 poison, i8 poison, i8 poison, i8 poison, i8 poison, i8 poison>)
// LLVM: [[TMP1:%.*]] = extractelement <8 x i8> [[VQSHLB_N_S8]], i64 0
// LLVM: ret i8 [[TMP1]]
  return (int8_t)vqshlb_n_s8(a, 7);
}

// ALL-LABEL: @test_vqshlh_n_s16(
int16_t test_vqshlh_n_s16(int16_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<15> : !s16i
// CIR: [[AMT:%.*]] = cir.vec.insert [[IMM]], {{.*}} : !cir.vector<4 x !s16i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: i16 {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
// LLVM: [[VQSHLH_N_S16:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshl.v4i16(<4 x i16> [[TMP0]], <4 x i16> <i16 15, i16 poison, i16 poison, i16 poison>)
// LLVM: [[TMP1:%.*]] = extractelement <4 x i16> [[VQSHLH_N_S16]], i64 0
// LLVM: ret i16 [[TMP1]]
  return (int16_t)vqshlh_n_s16(a, 15);
}

// ALL-LABEL: @test_vqshls_n_s32(
int32_t test_vqshls_n_s32(int32_t a) {
// CIR: [[AMT:%.*]] = cir.const #cir.int<31> : !s32i
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!s32i, !s32i) -> !s32i

// LLVM-SAME: i32 {{.*}}[[A:%.*]])
// LLVM: [[VQSHLS_N_S32:%.*]] = call i32 @llvm.aarch64.neon.sqshl.i32(i32 [[A]], i32 31)
// LLVM: ret i32 [[VQSHLS_N_S32]]
  return (int32_t)vqshls_n_s32(a, 31);
}

// ALL-LABEL: @test_vqshl_n_s8(
int8x8_t test_vqshl_n_s8(int8x8_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !s8i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !s8i, !cir.vector<8 x !s8i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]])
// LLVM: [[VQSHL_N:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshl.v8i8(<8 x i8> [[A]], <8 x i8> zeroinitializer)
// LLVM: ret <8 x i8> [[VQSHL_N]]
  return vqshl_n_s8(a, 0);
}

// ALL-LABEL: @test_vqshlq_n_s8(
int8x16_t test_vqshlq_n_s8(int8x16_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !s8i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !s8i, !cir.vector<16 x !s8i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]])
// LLVM: [[VQSHL_N:%.*]] = call <16 x i8> @llvm.aarch64.neon.sqshl.v16i8(<16 x i8> [[A]], <16 x i8> zeroinitializer)
// LLVM: ret <16 x i8> [[VQSHL_N]]
  return vqshlq_n_s8(a, 0);
}

// ALL-LABEL: @test_vqshl_n_s16(
int16x4_t test_vqshl_n_s16(int16x4_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !s16i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !s16i, !cir.vector<4 x !s16i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM: [[VQSHL_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshl.v4i16(<4 x i16> [[VQSHL_N]], <4 x i16> zeroinitializer)
// LLVM: ret <4 x i16> [[VQSHL_N1]]
  return vqshl_n_s16(a, 0);
}

// ALL-LABEL: @test_vqshlq_n_s16(
int16x8_t test_vqshlq_n_s16(int16x8_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !s16i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !s16i, !cir.vector<8 x !s16i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VQSHL_N1:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqshl.v8i16(<8 x i16> [[VQSHL_N]], <8 x i16> zeroinitializer)
// LLVM: ret <8 x i16> [[VQSHL_N1]]
  return vqshlq_n_s16(a, 0);
}

// ALL-LABEL: @test_vqshl_n_s32(
int32x2_t test_vqshl_n_s32(int32x2_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !s32i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !s32i, !cir.vector<2 x !s32i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM: [[VQSHL_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqshl.v2i32(<2 x i32> [[VQSHL_N]], <2 x i32> zeroinitializer)
// LLVM: ret <2 x i32> [[VQSHL_N1]]
  return vqshl_n_s32(a, 0);
}

// ALL-LABEL: @test_vqshlq_n_s32(
int32x4_t test_vqshlq_n_s32(int32x4_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !s32i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !s32i, !cir.vector<4 x !s32i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM: [[VQSHL_N1:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqshl.v4i32(<4 x i32> [[VQSHL_N]], <4 x i32> zeroinitializer)
// LLVM: ret <4 x i32> [[VQSHL_N1]]
  return vqshlq_n_s32(a, 0);
}

// ALL-LABEL: @test_vqshlq_n_s64(
int64x2_t test_vqshlq_n_s64(int64x2_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !s64i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !s64i, !cir.vector<2 x !s64i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VQSHL_N1:%.*]] = call <2 x i64> @llvm.aarch64.neon.sqshl.v2i64(<2 x i64> [[VQSHL_N]], <2 x i64> zeroinitializer)
// LLVM: ret <2 x i64> [[VQSHL_N1]]
  return vqshlq_n_s64(a, 0);
}

// ALL-LABEL: @test_vqshl_n_u8(
uint8x8_t test_vqshl_n_u8(uint8x8_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !u8i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u8i, !cir.vector<8 x !u8i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]])
// LLVM: [[VQSHL_N:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqshl.v8i8(<8 x i8> [[A]], <8 x i8> zeroinitializer)
// LLVM: ret <8 x i8> [[VQSHL_N]]
  return vqshl_n_u8(a, 0);
}

// ALL-LABEL: @test_vqshlq_n_u8(
uint8x16_t test_vqshlq_n_u8(uint8x16_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !u8i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u8i, !cir.vector<16 x !u8i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]])
// LLVM: [[VQSHL_N:%.*]] = call <16 x i8> @llvm.aarch64.neon.uqshl.v16i8(<16 x i8> [[A]], <16 x i8> zeroinitializer)
// LLVM: ret <16 x i8> [[VQSHL_N]]
  return vqshlq_n_u8(a, 0);
}

// ALL-LABEL: @test_vqshl_n_u16(
uint16x4_t test_vqshl_n_u16(uint16x4_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !u16i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u16i, !cir.vector<4 x !u16i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM: [[VQSHL_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqshl.v4i16(<4 x i16> [[VQSHL_N]], <4 x i16> zeroinitializer)
// LLVM: ret <4 x i16> [[VQSHL_N1]]
  return vqshl_n_u16(a, 0);
}

// ALL-LABEL: @test_vqshlq_n_u16(
uint16x8_t test_vqshlq_n_u16(uint16x8_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !u16i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u16i, !cir.vector<8 x !u16i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VQSHL_N1:%.*]] = call <8 x i16> @llvm.aarch64.neon.uqshl.v8i16(<8 x i16> [[VQSHL_N]], <8 x i16> zeroinitializer)
// LLVM: ret <8 x i16> [[VQSHL_N1]]
  return vqshlq_n_u16(a, 0);
}

// ALL-LABEL: @test_vqshl_n_u32(
uint32x2_t test_vqshl_n_u32(uint32x2_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !u32i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u32i, !cir.vector<2 x !u32i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM: [[VQSHL_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.uqshl.v2i32(<2 x i32> [[VQSHL_N]], <2 x i32> zeroinitializer)
// LLVM: ret <2 x i32> [[VQSHL_N1]]
  return vqshl_n_u32(a, 0);
}

// ALL-LABEL: @test_vqshlq_n_u32(
uint32x4_t test_vqshlq_n_u32(uint32x4_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !u32i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u32i, !cir.vector<4 x !u32i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM: [[VQSHL_N1:%.*]] = call <4 x i32> @llvm.aarch64.neon.uqshl.v4i32(<4 x i32> [[VQSHL_N]], <4 x i32> zeroinitializer)
// LLVM: ret <4 x i32> [[VQSHL_N1]]
  return vqshlq_n_u32(a, 0);
}

// ALL-LABEL: @test_vqshlq_n_u64(
uint64x2_t test_vqshlq_n_u64(uint64x2_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<0> : !u64i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u64i, !cir.vector<2 x !u64i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<2 x !u64i>, !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VQSHL_N1:%.*]] = call <2 x i64> @llvm.aarch64.neon.uqshl.v2i64(<2 x i64> [[VQSHL_N]], <2 x i64> zeroinitializer)
// LLVM: ret <2 x i64> [[VQSHL_N1]]
  return vqshlq_n_u64(a, 0);
}

// ALL-LABEL: @test_vqshl_n_s64(
int64x1_t test_vqshl_n_s64(int64x1_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<1> : !s64i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !s64i, !cir.vector<1 x !s64i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshl" {{%.*}}, [[AMT]] : (!cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VQSHL_N1:%.*]] = call <1 x i64> @llvm.aarch64.neon.sqshl.v1i64(<1 x i64> [[VQSHL_N]], <1 x i64> splat (i64 1))
// LLVM: ret <1 x i64> [[VQSHL_N1]]
  return vqshl_n_s64(a, 1);
}

// ALL-LABEL: @test_vqshlb_n_u8(
uint8_t test_vqshlb_n_u8(uint8_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<7> : !u8i
// CIR: [[AMT:%.*]] = cir.vec.insert [[IMM]], {{.*}} : !cir.vector<8 x !u8i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: i8 {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <8 x i8> poison, i8 [[A]], i64 0
// LLVM: [[VQSHLB_N_U8:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqshl.v8i8(<8 x i8> [[TMP0]], <8 x i8> <i8 7, i8 poison, i8 poison, i8 poison, i8 poison, i8 poison, i8 poison, i8 poison>)
// LLVM: [[TMP1:%.*]] = extractelement <8 x i8> [[VQSHLB_N_U8]], i64 0
// LLVM: ret i8 [[TMP1]]
  return (uint8_t)vqshlb_n_u8(a, 7);
}

// ALL-LABEL: @test_vqshlh_n_u16(
uint16_t test_vqshlh_n_u16(uint16_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<15> : !u16i
// CIR: [[AMT:%.*]] = cir.vec.insert [[IMM]], {{.*}} : !cir.vector<4 x !u16i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: i16 {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
// LLVM: [[VQSHLH_N_U16:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqshl.v4i16(<4 x i16> [[TMP0]], <4 x i16> <i16 15, i16 poison, i16 poison, i16 poison>)
// LLVM: [[TMP1:%.*]] = extractelement <4 x i16> [[VQSHLH_N_U16]], i64 0
// LLVM: ret i16 [[TMP1]]
  return (uint16_t)vqshlh_n_u16(a, 15);
}

// ALL-LABEL: @test_vqshls_n_u32(
uint32_t test_vqshls_n_u32(uint32_t a) {
// CIR: [[AMT:%.*]] = cir.const #cir.int<31> : !s32i
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!u32i, !s32i) -> !u32i

// LLVM-SAME: i32 {{.*}}[[A:%.*]])
// LLVM: [[VQSHLS_N_U32:%.*]] = call i32 @llvm.aarch64.neon.uqshl.i32(i32 [[A]], i32 31)
// LLVM: ret i32 [[VQSHLS_N_U32]]
  return (uint32_t)vqshls_n_u32(a, 31);
}

// ALL-LABEL: @test_vqshl_n_u64(
uint64x1_t test_vqshl_n_u64(uint64x1_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<1> : !u64i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u64i, !cir.vector<1 x !u64i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.uqshl" {{%.*}}, [[AMT]] : (!cir.vector<1 x !u64i>, !cir.vector<1 x !u64i>) -> !cir.vector<1 x !u64i>

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[VQSHL_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VQSHL_N1:%.*]] = call <1 x i64> @llvm.aarch64.neon.uqshl.v1i64(<1 x i64> [[VQSHL_N]], <1 x i64> splat (i64 1))
// LLVM: ret <1 x i64> [[VQSHL_N1]]
  return vqshl_n_u64(a, 1);
}

// ALL-LABEL: @test_vqshlub_n_s8(
int8_t test_vqshlub_n_s8(int8_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<7> : !s8i
// CIR: [[AMT:%.*]] = cir.vec.insert [[IMM]], {{.*}} : !cir.vector<8 x !s8i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: i8 {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <8 x i8> poison, i8 [[A]], i64 0
// LLVM: [[VQSHLUB_N_S8:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshlu.v8i8(<8 x i8> [[TMP0]], <8 x i8> <i8 7, i8 poison, i8 poison, i8 poison, i8 poison, i8 poison, i8 poison, i8 poison>)
// LLVM: [[TMP1:%.*]] = extractelement <8 x i8> [[VQSHLUB_N_S8]], i64 0
// LLVM: ret i8 [[TMP1]]
  return (int8_t)vqshlub_n_s8(a, 7);
}

// ALL-LABEL: @test_vqshluh_n_s16(
int16_t test_vqshluh_n_s16(int16_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<15> : !s16i
// CIR: [[AMT:%.*]] = cir.vec.insert [[IMM]], {{.*}} : !cir.vector<4 x !s16i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: i16 {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
// LLVM: [[VQSHLUH_N_S16:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshlu.v4i16(<4 x i16> [[TMP0]], <4 x i16> <i16 15, i16 poison, i16 poison, i16 poison>)
// LLVM: [[TMP1:%.*]] = extractelement <4 x i16> [[VQSHLUH_N_S16]], i64 0
// LLVM: ret i16 [[TMP1]]
  return (int16_t)vqshluh_n_s16(a, 15);
}

// ALL-LABEL: @test_vqshlus_n_s32(
int32_t test_vqshlus_n_s32(int32_t a) {
// CIR: [[AMT:%.*]] = cir.const #cir.int<31> : !s32i
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!s32i, !s32i) -> !s32i

// LLVM-SAME: i32 {{.*}}[[A:%.*]])
// LLVM: [[VQSHLUS_N_S32:%.*]] = call i32 @llvm.aarch64.neon.sqshlu.i32(i32 [[A]], i32 31)
// LLVM: ret i32 [[VQSHLUS_N_S32]]
  return (int32_t)vqshlus_n_s32(a, 31);
}

// ALL-LABEL: @test_vqshlu_n_s64(
uint64x1_t test_vqshlu_n_s64(int64x1_t a) {
// CIR: [[IMM:%.*]] = cir.const #cir.int<1> : !u64i
// CIR: [[AMT:%.*]] = cir.vec.splat [[IMM]] : !u64i, !cir.vector<1 x !u64i>
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.sqshlu" {{%.*}}, [[AMT]] : (!cir.vector<1 x !u64i>, !cir.vector<1 x !u64i>) -> !cir.vector<1 x !u64i>

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[VQSHLU_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VQSHLU_N1:%.*]] = call <1 x i64> @llvm.aarch64.neon.sqshlu.v1i64(<1 x i64> [[VQSHLU_N]], <1 x i64> splat (i64 1))
// LLVM: ret <1 x i64> [[VQSHLU_N1]]
  return vqshlu_n_s64(a, 1);
}

//===------------------------------------------------------===//
// 2.1.7.1 Negate
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#negate
//
// TODO: Implement the remaining intrinsics in this group
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vnegd_s64
// CIR-LABEL: @vnegd_s64
int64_t test_vnegd_s64(int64_t a) {
// CIR: cir.minus {{.*}} : !s64i

// LLVM-SAME: i64 {{.*}} [[A:%.*]])
// LLVM:          [[VNEGD_I:%.*]] = sub i64 0, [[A]]
// LLVM-NEXT:     ret i64 [[VNEGD_I]]
  return (int64_t)vnegd_s64(a);
}

//===------------------------------------------------------===//
// 2.1.2.2 Bitwise equal to zero
//===------------------------------------------------------===//
// LLVM-LABEL: @test_vceqz_s8(
// CIR-LABEL: @vceqz_s8(
uint8x8_t test_vceqz_s8(int8x8_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<8 x !s8i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]]) #[[ATTR0:[0-9]+]] {
// LLVM:    [[TMP0:%.*]] = icmp eq <8 x i8> [[A]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <8 x i1> [[TMP0]] to <8 x i8>
// LLVM-NEXT:    ret <8 x i8> [[VCEQZ_I]]
  return vceqz_s8(a);
}

// LLVM-LABEL: @test_vceqz_s16(
// CIR-LABEL: @vceqz_s16(
uint16x4_t test_vceqz_s16(int16x4_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<4 x !s16i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <4 x i16> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <4 x i1> [[TMP2]] to <4 x i16>
// LLVM-NEXT:    ret <4 x i16> [[VCEQZ_I]]
  return vceqz_s16(a);
}

// LLVM-LABEL: @test_vceqz_s32(
// CIR-LABEL: @vceqz_s32(
uint32x2_t test_vceqz_s32(int32x2_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<2 x !s32i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <2 x i32> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <2 x i1> [[TMP2]] to <2 x i32>
// LLVM-NEXT:    ret <2 x i32> [[VCEQZ_I]]
  return vceqz_s32(a);
}

// LLVM-LABEL: @test_vceqz_s64(
// CIR-LABEL: @vceqz_s64(
uint64x1_t test_vceqz_s64(int64x1_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<1 x !s64i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <1 x i64> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <1 x i1> [[TMP2]] to <1 x i64>
// LLVM-NEXT:    ret <1 x i64> [[VCEQZ_I]]
  return vceqz_s64(a);
}

// LLVM-LABEL: @test_vceqz_p64(
// CIR-LABEL: @vceqz_p64(
uint64x1_t test_vceqz_p64(poly64x1_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<1 x !s64i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <1 x i64> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <1 x i1> [[TMP2]] to <1 x i64>
// LLVM-NEXT:    ret <1 x i64> [[VCEQZ_I]]
  return vceqz_p64(a);
}

// LLVM-LABEL: @test_vceqzq_s8(
// CIR-LABEL: @vceqzq_s8(
uint8x16_t test_vceqzq_s8(int8x16_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<16 x !s8i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = icmp eq <16 x i8> [[A]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <16 x i1> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    ret <16 x i8> [[VCEQZ_I]]
  return vceqzq_s8(a);
}

// LLVM-LABEL: @test_vceqzq_s16(
// CIR-LABEL: @vceqzq_s16(
uint16x8_t test_vceqzq_s16(int16x8_t a) {
// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <8 x i16> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <8 x i1> [[TMP2]] to <8 x i16>
// LLVM-NEXT:    ret <8 x i16> [[VCEQZ_I]]
  return vceqzq_s16(a);
}

// LLVM-LABEL: @test_vceqzq_s32(
// CIR-LABEL: @vceqzq_s32(
uint32x4_t test_vceqzq_s32(int32x4_t a) {
// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <4 x i32> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <4 x i1> [[TMP2]] to <4 x i32>
// LLVM-NEXT:    ret <4 x i32> [[VCEQZ_I]]
  return vceqzq_s32(a);
}

// LLVM-LABEL: @test_vceqzq_s64(
// CIR-LABEL: @vceqzq_s64(
uint64x2_t test_vceqzq_s64(int64x2_t a) {
// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <2 x i64> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <2 x i1> [[TMP2]] to <2 x i64>
// LLVM-NEXT:    ret <2 x i64> [[VCEQZ_I]]
  return vceqzq_s64(a);
}

// LLVM-LABEL: @test_vceqz_u8(
// CIR-LABEL: @vceqz_u8(
uint8x8_t test_vceqz_u8(uint8x8_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<8 x !u8i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = icmp eq <8 x i8> [[A]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <8 x i1> [[TMP0]] to <8 x i8>
// LLVM-NEXT:    ret <8 x i8> [[VCEQZ_I]]
  return vceqz_u8(a);
}

// LLVM-LABEL: @test_vceqz_u16(
// CIR-LABEL: @vceqz_u16(
uint16x4_t test_vceqz_u16(uint16x4_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !u16i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<4 x !u16i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<4 x !u16i>, !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <4 x i16> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <4 x i1> [[TMP2]] to <4 x i16>
// LLVM-NEXT:    ret <4 x i16> [[VCEQZ_I]]
  return vceqz_u16(a);
}

// LLVM-LABEL: @test_vceqz_u32(
// CIR-LABEL: @vceqz_u32(
uint32x2_t test_vceqz_u32(uint32x2_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !u32i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<2 x !u32i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<2 x !u32i>, !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <2 x i32> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <2 x i1> [[TMP2]] to <2 x i32>
// LLVM-NEXT:    ret <2 x i32> [[VCEQZ_I]]
  return vceqz_u32(a);
}

// LLVM-LABEL: @test_vceqz_u64(
// CIR-LABEL: @vceqz_u64(
uint64x1_t test_vceqz_u64(uint64x1_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !u64i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<1 x !u64i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<1 x !u64i>, !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <1 x i64> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <1 x i1> [[TMP2]] to <1 x i64>
// LLVM-NEXT:    ret <1 x i64> [[VCEQZ_I]]
  return vceqz_u64(a);
}

// LLVM-LABEL: @test_vceqzq_u8(
// CIR-LABEL: @vceqzq_u8(
uint8x16_t test_vceqzq_u8(uint8x16_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<16 x !u8i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = icmp eq <16 x i8> [[A]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <16 x i1> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    ret <16 x i8> [[VCEQZ_I]]
  return vceqzq_u8(a);
}

// LLVM-LABEL: @test_vceqzq_u16(
// CIR-LABEL: @vceqzq_u16(
uint16x8_t test_vceqzq_u16(uint16x8_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<8 x !u16i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<8 x !u16i>, !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <8 x i16> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <8 x i1> [[TMP2]] to <8 x i16>
// LLVM-NEXT:    ret <8 x i16> [[VCEQZ_I]]
  return vceqzq_u16(a);
}

// LLVM-LABEL: @test_vceqzq_u32(
// CIR-LABEL: @vceqzq_u32(
uint32x4_t test_vceqzq_u32(uint32x4_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<4 x !u32i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<4 x !u32i>, !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <4 x i32> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <4 x i1> [[TMP2]] to <4 x i32>
// LLVM-NEXT:    ret <4 x i32> [[VCEQZ_I]]
  return vceqzq_u32(a);
}

// LLVM-LABEL: @test_vceqzq_u64(
// CIR-LABEL: @vceqzq_u64(
uint64x2_t test_vceqzq_u64(uint64x2_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !u64i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<2 x !u64i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<2 x !u64i>, !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <2 x i64> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <2 x i1> [[TMP2]] to <2 x i64>
// LLVM-NEXT:    ret <2 x i64> [[VCEQZ_I]]
  return vceqzq_u64(a);
}

// LLVM-LABEL: @test_vceqz_f32(
// CIR-LABEL: @vceqz_f32(
uint32x2_t test_vceqz_f32(float32x2_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !cir.float>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<2 x !cir.float>
// CIR:   cir.vec.fcmp(oeq, {{%.*}}, [[C_0]]) : !cir.vector<2 x !cir.float>, !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM-NEXT:    [[TMP3:%.*]] = fcmp oeq <2 x float> [[TMP2]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <2 x i1> [[TMP3]] to <2 x i32>
// LLVM-NEXT:    ret <2 x i32> [[VCEQZ_I]]
  return vceqz_f32(a);
}

// LLVM-LABEL: @test_vceqz_f64(
// CIR-LABEL: @vceqz_f64(
uint64x1_t test_vceqz_f64(float64x1_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !cir.double>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<1 x !cir.double>
// CIR:   cir.vec.fcmp(oeq, {{%.*}}, [[C_0]]) : !cir.vector<1 x !cir.double>, !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM-NEXT:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM-NEXT:    [[TMP3:%.*]] = fcmp oeq <1 x double> [[TMP2]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <1 x i1> [[TMP3]] to <1 x i64>
// LLVM-NEXT:    ret <1 x i64> [[VCEQZ_I]]
  return vceqz_f64(a);
}

// LLVM-LABEL: @test_vceqzq_f32(
// CIR-LABEL: @vceqzq_f32(
uint32x4_t test_vceqzq_f32(float32x4_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !cir.float>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<4 x !cir.float>
// CIR:   cir.vec.fcmp(oeq, {{%.*}}, [[C_0]]) : !cir.vector<4 x !cir.float>, !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM-NEXT:    [[TMP3:%.*]] = fcmp oeq <4 x float> [[TMP2]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <4 x i1> [[TMP3]] to <4 x i32>
// LLVM-NEXT:    ret <4 x i32> [[VCEQZ_I]]
  return vceqzq_f32(a);
}

// LLVM-LABEL: @test_vceqzq_f64(
// CIR-LABEL: @vceqzq_f64(
uint64x2_t test_vceqzq_f64(float64x2_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !cir.double>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<2 x !cir.double>
// CIR:   cir.vec.fcmp(oeq, {{%.*}}, [[C_0]]) : !cir.vector<2 x !cir.double>, !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM-NEXT:    [[TMP3:%.*]] = fcmp oeq <2 x double> [[TMP2]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <2 x i1> [[TMP3]] to <2 x i64>
// LLVM-NEXT:    ret <2 x i64> [[VCEQZ_I]]
  return vceqzq_f64(a);
}

// LLVM-LABEL: @test_vceqz_p8(
// CIR-LABEL: @vceqz_p8(
uint8x8_t test_vceqz_p8(poly8x8_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<8 x !s8i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = icmp eq <8 x i8> [[A]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <8 x i1> [[TMP0]] to <8 x i8>
// LLVM-NEXT:    ret <8 x i8> [[VCEQZ_I]]
  return vceqz_p8(a);
}

// LLVM-LABEL: @test_vceqzq_p8(
// CIR-LABEL: @vceqzq_p8(
uint8x16_t test_vceqzq_p8(poly8x16_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<16 x !s8i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = icmp eq <16 x i8> [[A]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <16 x i1> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    ret <16 x i8> [[VCEQZ_I]]
  return vceqzq_p8(a);
}

// LLVM-LABEL: @test_vceqzq_p64(
// CIR-LABEL: @vceqzq_p64(
uint64x2_t test_vceqzq_p64(poly64x2_t a) {
// CIR:   cir.cast bitcast {{%.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
// CIR:   [[C_0:%.*]] = cir.const #cir.zero : !cir.vector<2 x !s64i>
// CIR:   cir.vec.cmp(eq, {{%.*}}, [[C_0]]) : !cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = icmp eq <2 x i64> [[TMP1]], zeroinitializer
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext <2 x i1> [[TMP2]] to <2 x i64>
// LLVM-NEXT:    ret <2 x i64> [[VCEQZ_I]]
  return vceqzq_p64(a);
}

// LLVM-LABEL: @test_vceqzd_s64
// CIR-LABEL: @vceqzd_s64
uint64_t test_vceqzd_s64(int64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.int<0>
// CIR:   [[CMP:%.*]] = cir.cmp eq %{{.*}}, [[C_0]] : !s64i
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: i64{{.*}} [[A:%.*]])
// LLVM:          [[TMP0:%.*]] = icmp eq i64 [[A]], 0
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCEQZ_I]]
  return (uint64_t)vceqzd_s64(a);
}

// LLVM-LABEL: @test_vceqzd_u64(
// CIR-LABEL: @vceqzd_u64(
int64_t test_vceqzd_u64(int64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.int<0>
// CIR:   [[CMP:%.*]] = cir.cmp eq %{{.*}}, [[C_0]] : !u64i
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: i64 {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = icmp eq i64 [[A]], 0
// LLVM-NEXT:    [[VCEQZD_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCEQZD_I]]
  return (int64_t)vceqzd_u64(a);
}

// LLVM-LABEL: @test_vceqzs_f32(
// CIR-LABEL: @vceqzs_f32(
uint32_t test_vceqzs_f32(float32_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp oeq %{{.*}}, [[C_0]] : !cir.float
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u32i

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp oeq float [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext i1 [[TMP0]] to i32
// LLVM-NEXT:    ret i32 [[VCEQZ_I]]
  return (uint32_t)vceqzs_f32(a);
}

// LLVM-LABEL: @test_vceqzd_f64(
// CIR-LABEL: @vceqzd_f64(
uint64_t test_vceqzd_f64(float64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp oeq %{{.*}}, [[C_0]] : !cir.double
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i


// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp oeq double [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCEQZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCEQZ_I]]
  return (uint64_t)vceqzd_f64(a);
}

// LLVM-LABEL: @test_vcgezd_s64(
// CIR-LABEL: @vcgezd_s64(
uint64_t test_vcgezd_s64(int64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.int<0>
// CIR:   [[CMP:%.*]] = cir.cmp ge %{{.*}}, [[C_0]] : !s64i
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: i64 {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = icmp sge i64 [[A]], 0
// LLVM-NEXT:    [[VCGEZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCGEZ_I]]
  return (uint64_t)vcgezd_s64(a);
}

// LLVM-LABEL: @test_vcgezs_f32(
// CIR-LABEL: @vcgezs_f32(
uint32_t test_vcgezs_f32(float32_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp oge %{{.*}}, [[C_0]] : !cir.float
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u32i

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp oge float [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCGEZ_I:%.*]] = sext i1 [[TMP0]] to i32
// LLVM-NEXT:    ret i32 [[VCGEZ_I]]
  return (uint32_t)vcgezs_f32(a);
}

// LLVM-LABEL: @test_vcgezd_f64(
// CIR-LABEL: @vcgezd_f64(
uint64_t test_vcgezd_f64(float64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp oge %{{.*}}, [[C_0]] : !cir.double
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp oge double [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCGEZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCGEZ_I]]
  return (uint64_t)vcgezd_f64(a);
}

// LLVM-LABEL: @test_vclezd_s64(
// CIR-LABEL: @vclezd_s64(
uint64_t test_vclezd_s64(int64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.int<0>
// CIR:   [[CMP:%.*]] = cir.cmp le %{{.*}}, [[C_0]] : !s64i
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: i64 {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = icmp sle i64 [[A]], 0
// LLVM-NEXT:    [[VCLEZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCLEZ_I]]
  return (uint64_t)vclezd_s64(a);
}

// LLVM-LABEL: @test_vclezs_f32(
// CIR-LABEL: @vclezs_f32(
uint32_t test_vclezs_f32(float32_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp ole %{{.*}}, [[C_0]] : !cir.float
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u32i

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp ole float [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCLEZ_I:%.*]] = sext i1 [[TMP0]] to i32
// LLVM-NEXT:    ret i32 [[VCLEZ_I]]
  return (uint32_t)vclezs_f32(a);
}

// LLVM-LABEL: @test_vclezd_f64(
// CIR-LABEL: @vclezd_f64(
uint64_t test_vclezd_f64(float64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp ole %{{.*}}, [[C_0]] : !cir.double
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp ole double [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCLEZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCLEZ_I]]
  return (uint64_t)vclezd_f64(a);
}

// LLVM-LABEL: @test_vcgtzd_s64(
// CIR-LABEL: @vcgtzd_s64(
uint64_t test_vcgtzd_s64(int64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.int<0>
// CIR:   [[CMP:%.*]] = cir.cmp gt %{{.*}}, [[C_0]] : !s64i
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: i64 {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = icmp sgt i64 [[A]], 0
// LLVM-NEXT:    [[VCGTZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCGTZ_I]]
  return (uint64_t)vcgtzd_s64(a);
}

// LLVM-LABEL: @test_vcgtzs_f32(
// CIR-LABEL: @vcgtzs_f32(
uint32_t test_vcgtzs_f32(float32_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp ogt %{{.*}}, [[C_0]] : !cir.float
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u32i

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp ogt float [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCGTZ_I:%.*]] = sext i1 [[TMP0]] to i32
// LLVM-NEXT:    ret i32 [[VCGTZ_I]]
  return (uint32_t)vcgtzs_f32(a);
}

// LLVM-LABEL: @test_vcgtzd_f64(
// CIR-LABEL: @vcgtzd_f64(
uint64_t test_vcgtzd_f64(float64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp ogt %{{.*}}, [[C_0]] : !cir.double
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp ogt double [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCGTZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCGTZ_I]]
  return (uint64_t)vcgtzd_f64(a);
}

// LLVM-LABEL: @test_vcltzd_s64(
// CIR-LABEL: @vcltzd_s64(
uint64_t test_vcltzd_s64(int64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.int<0>
// CIR:   [[CMP:%.*]] = cir.cmp lt %{{.*}}, [[C_0]] : !s64i
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: i64 {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = icmp slt i64 [[A]], 0
// LLVM-NEXT:    [[VCLTZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCLTZ_I]]
  return (uint64_t)vcltzd_s64(a);
}

// LLVM-LABEL: @test_vcltzs_f32(
// CIR-LABEL: @vcltzs_f32(
uint32_t test_vcltzs_f32(float32_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp olt %{{.*}}, [[C_0]] : !cir.float
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u32i

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp olt float [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCLTZ_I:%.*]] = sext i1 [[TMP0]] to i32
// LLVM-NEXT:    ret i32 [[VCLTZ_I]]
  return (uint32_t)vcltzs_f32(a);
}

// LLVM-LABEL: @test_vcltzd_f64(
// CIR-LABEL: @vcltzd_f64(
uint64_t test_vcltzd_f64(float64_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp olt %{{.*}}, [[C_0]] : !cir.double
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u64i

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = fcmp olt double [[A]], 0.000000e+00
// LLVM-NEXT:    [[VCLTZ_I:%.*]] = sext i1 [[TMP0]] to i64
// LLVM-NEXT:    ret i64 [[VCLTZ_I]]
  return (uint64_t)vcltzd_f64(a);
}


//===------------------------------------------------------===//
// 2.1.1.6.1. Absolute difference
//===------------------------------------------------------===//
// LLVM-LABEL: @test_vabd_s8(
// CIR-LABEL: @vabd_s8(
int8x8_t test_vabd_s8(int8x8_t v1, int8x8_t v2) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.sabd" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> {{.*}} [[V2:%.*]])
// LLVM:         [[VABD_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sabd.v8i8(<8 x i8> [[V1]], <8 x i8> [[V2]])
// LLVM-NEXT:    ret <8 x i8> [[VABD_I]]
  return vabd_s8(v1, v2);
}

// LLVM-LABEL: @test_vabd_s16(
// CIR-LABEL: @vabd_s16(
int16x4_t test_vabd_s16(int16x4_t v1, int16x4_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.sabd" [[V1]], [[V2]]

// LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <4 x i16> [[V1]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sabd.v4i16(<4 x i16> [[VABD_I]], <4 x i16> [[VABD1_I]])
// LLVM-NEXT:    ret <4 x i16> [[VABD2_I]]
  return vabd_s16(v1, v2);
}

// LLVM-LABEL: @test_vabd_s32(
// CIR-LABEL: @vabd_s32(
int32x2_t test_vabd_s32(int32x2_t v1, int32x2_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.sabd" [[V1]], [[V2]]

// LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <2 x i32> [[V1]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sabd.v2i32(<2 x i32> [[VABD_I]], <2 x i32> [[VABD1_I]])
// LLVM-NEXT:    ret <2 x i32> [[VABD2_I]]
  return vabd_s32(v1, v2);
}

// LLVM-LABEL: @test_vabd_u8(
// CIR-LABEL: @vabd_u8(
uint8x8_t test_vabd_u8(uint8x8_t v1, uint8x8_t v2) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uabd" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> {{.*}} [[V2:%.*]])
// LLVM:         [[VABD_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.uabd.v8i8(<8 x i8> [[V1]], <8 x i8> [[V2]])
// LLVM-NEXT:    ret <8 x i8> [[VABD_I]]
  return vabd_u8(v1, v2);
}

// LLVM-LABEL: @test_vabd_u16(
// CIR-LABEL: @vabd_u16(
uint16x4_t test_vabd_u16(uint16x4_t v1, uint16x4_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !u16i>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !u16i>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.uabd" [[V1]], [[V2]]

// LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <4 x i16> [[V1]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.uabd.v4i16(<4 x i16> [[VABD_I]], <4 x i16> [[VABD1_I]])
// LLVM-NEXT:    ret <4 x i16> [[VABD2_I]]
  return vabd_u16(v1, v2);
}

// LLVM-LABEL: @test_vabd_u32(
// CIR-LABEL: @vabd_u32(
uint32x2_t test_vabd_u32(uint32x2_t v1, uint32x2_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !u32i>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !u32i>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.uabd" [[V1]], [[V2]]

// LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <2 x i32> [[V1]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.uabd.v2i32(<2 x i32> [[VABD_I]], <2 x i32> [[VABD1_I]])
// LLVM-NEXT:    ret <2 x i32> [[VABD2_I]]
  return vabd_u32(v1, v2);
}

// LLVM-LABEL: @test_vabd_f32(
// CIR-LABEL: @vabd_f32(
float32x2_t test_vabd_f32(float32x2_t v1, float32x2_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !cir.float>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !cir.float>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.fabd" [[V1]], [[V2]]

// LLVM-SAME: <2 x float> {{.*}} [[V1:%.*]], <2 x float> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <2 x float> [[V1]] to <2 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x float> [[V2]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fabd.v2f32(<2 x float> [[VABD_I]], <2 x float> [[VABD1_I]])
// LLVM-NEXT:    ret <2 x float> [[VABD2_I]]
  return vabd_f32(v1, v2);
}

// LLVM-LABEL: @test_vabd_f64(
// CIR-LABEL: @vabd_f64(
float64x1_t test_vabd_f64(float64x1_t v1, float64x1_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !cir.double>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !cir.double>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.fabd" [[V1]], [[V2]]

// LLVM-SAME: <1 x double> {{.*}} [[V1:%.*]], <1 x double> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <1 x double> [[V1]] to i64
// LLVM-NEXT:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <1 x double> [[V2]] to i64
// LLVM-NEXT:    [[__P1_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP1]], i64 0
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <1 x i64> [[__P1_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <1 x double>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <1 x double>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <1 x double> @llvm.aarch64.neon.fabd.v1f64(<1 x double> [[VABD_I]], <1 x double> [[VABD1_I]])
// LLVM-NEXT:    ret <1 x double> [[VABD2_I]]
  return vabd_f64(v1, v2);
}

// LLVM-LABEL: @test_vabdq_s8(
// CIR-LABEL: @vabdq_s8(
int8x16_t test_vabdq_s8(int8x16_t v1, int8x16_t v2) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.sabd" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> {{.*}} [[V2:%.*]])
// LLVM:    [[VABD_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.sabd.v16i8(<16 x i8> [[V1]], <16 x i8> [[V2]])
// LLVM-NEXT:    ret <16 x i8> [[VABD_I]]
  return vabdq_s8(v1, v2);
}

// LLVM-LABEL: @test_vabdq_s16(
// CIR-LABEL: @vabdq_s16(
int16x8_t test_vabdq_s16(int16x8_t v1, int16x8_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.sabd" [[V1]], [[V2]]

// LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <8 x i16> [[V1]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sabd.v8i16(<8 x i16> [[VABD_I]], <8 x i16> [[VABD1_I]])
// LLVM-NEXT:    ret <8 x i16> [[VABD2_I]]
  return vabdq_s16(v1, v2);
}

// LLVM-LABEL: @test_vabdq_s32(
// CIR-LABEL: @vabdq_s32(
int32x4_t test_vabdq_s32(int32x4_t v1, int32x4_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.sabd" [[V1]], [[V2]]

// LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <4 x i32> [[V1]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sabd.v4i32(<4 x i32> [[VABD_I]], <4 x i32> [[VABD1_I]])
// LLVM-NEXT:    ret <4 x i32> [[VABD2_I]]
  return vabdq_s32(v1, v2);
}

// LLVM-LABEL: @test_vabdq_u8(
// CIR-LABEL: @vabdq_u8(
uint8x16_t test_vabdq_u8(uint8x16_t v1, uint8x16_t v2) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uabd" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> {{.*}} [[V2:%.*]])
// LLVM:    [[VABD_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.uabd.v16i8(<16 x i8> [[V1]], <16 x i8> [[V2]])
// LLVM-NEXT:    ret <16 x i8> [[VABD_I]]
  return vabdq_u8(v1, v2);
}

// LLVM-LABEL: @test_vabdq_u16(
// CIR-LABEL: @vabdq_u16(
uint16x8_t test_vabdq_u16(uint16x8_t v1, uint16x8_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.uabd" [[V1]], [[V2]]

// LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <8 x i16> [[V1]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.uabd.v8i16(<8 x i16> [[VABD_I]], <8 x i16> [[VABD1_I]])
// LLVM-NEXT:    ret <8 x i16> [[VABD2_I]]
  return vabdq_u16(v1, v2);
}

// LLVM-LABEL: @test_vabdq_u32(
// CIR-LABEL: @vabdq_u32(
uint32x4_t test_vabdq_u32(uint32x4_t v1, uint32x4_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.uabd" [[V1]], [[V2]]

// LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <4 x i32> [[V1]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.uabd.v4i32(<4 x i32> [[VABD_I]], <4 x i32> [[VABD1_I]])
// LLVM-NEXT:    ret <4 x i32> [[VABD2_I]]
  return vabdq_u32(v1, v2);
}

// LLVM-LABEL: @test_vabdq_f32(
// CIR-LABEL: @vabdq_f32(
float32x4_t test_vabdq_f32(float32x4_t v1, float32x4_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !cir.float>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !cir.float>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.fabd" [[V1]], [[V2]]

// LLVM-SAME: <4 x float> {{.*}} [[V1:%.*]], <4 x float> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <4 x float> [[V1]] to <4 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x float> [[V2]] to <4 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.fabd.v4f32(<4 x float> [[VABD_I]], <4 x float> [[VABD1_I]])
// LLVM-NEXT:    ret <4 x float> [[VABD2_I]]
  return vabdq_f32(v1, v2);
}

// LLVM-LABEL: @test_vabdq_f64(
// CIR-LABEL: @vabdq_f64(
float64x2_t test_vabdq_f64(float64x2_t v1, float64x2_t v2) {
// CIR:   [[V1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !cir.double>
// CIR:   [[V2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !cir.double>
// CIR:   cir.call_llvm_intrinsic "aarch64.neon.fabd" [[V1]], [[V2]]

// LLVM-SAME: <2 x double> {{.*}} [[V1:%.*]], <2 x double> {{.*}} [[V2:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <2 x double> [[V1]] to <2 x i64>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x double> [[V2]] to <2 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.fabd.v2f64(<2 x double> [[VABD_I]], <2 x double> [[VABD1_I]])
// LLVM-NEXT:    ret <2 x double> [[VABD2_I]]
  return vabdq_f64(v1, v2);
}

// LLVM-LABEL: @test_vabds_f32(
// CIR-LABEL: @vabds_f32(
float32_t test_vabds_f32(float32_t a, float32_t b) {
// CIR:   cir.call_llvm_intrinsic "aarch64.sisd.fabd"

// LLVM-SAME: float {{.*}} [[A:%.*]], float noundef [[B:%.*]])
// LLVM:    [[VABDS_F32_I:%.*]] = call float @llvm.aarch64.sisd.fabd.f32(float [[A]], float [[B]])
// LLVM-NEXT:    ret float [[VABDS_F32_I]]
  return vabds_f32(a, b);
}

// LLVM-LABEL: @test_vabdd_f64(
// CIR-LABEL: @vabdd_f64(
float64_t test_vabdd_f64(float64_t a, float64_t b) {
// CIR:   cir.call_llvm_intrinsic "aarch64.sisd.fabd"

// LLVM-SAME: double {{.*}} [[A:%.*]], double noundef [[B:%.*]])
// LLVM:    [[VABDD_F64_I:%.*]] = call double @llvm.aarch64.sisd.fabd.f64(double [[A]], double [[B]])
// LLVM-NEXT:    ret double [[VABDD_F64_I]]
  return vabdd_f64(a, b);
}

//===------------------------------------------------------===//
// 2.1.1.6.3. Absolute difference and accumulate
//
// The following builtins expand to a call to vabd_{} builtins,
// which is reflected in the CIR output.
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vaba_u8(
// CIR-LABEL: @vaba_u8(
uint8x8_t test_vaba_u8(uint8x8_t v1, uint8x8_t v2, uint8x8_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabd_u8
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> {{.*}} [[V2:%.*]], <8 x i8> {{.*}} [[V3:%.*]])
// LLVM:         [[VABD_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.uabd.v8i8(<8 x i8> [[V2]], <8 x i8> [[V3]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <8 x i8> [[V1]], [[VABD_I]]
// LLVM-NEXT:    ret <8 x i8> [[ADD_I]]
  return vaba_u8(v1, v2, v3);
}

// LLVM-LABEL: @test_vaba_u16(
// CIR-LABEL: @vaba_u16(
uint16x4_t test_vaba_u16(uint16x4_t v1, uint16x4_t v2, uint16x4_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabd_u16
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> {{.*}} [[V2:%.*]], <4 x i16> {{.*}} [[V3:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[V3]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.uabd.v4i16(<4 x i16> [[VABD_I]], <4 x i16> [[VABD1_I]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <4 x i16> [[V1]], [[VABD2_I]]
// LLVM-NEXT:    ret <4 x i16> [[ADD_I]]
  return vaba_u16(v1, v2, v3);
}

// LLVM-LABEL: @test_vaba_u32(
// CIR-LABEL: @vaba_u32(
uint32x2_t test_vaba_u32(uint32x2_t v1, uint32x2_t v2, uint32x2_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabd_u32
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> {{.*}} [[V2:%.*]], <2 x i32> {{.*}} [[V3:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[V3]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.uabd.v2i32(<2 x i32> [[VABD_I]], <2 x i32> [[VABD1_I]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <2 x i32> [[V1]], [[VABD2_I]]
// LLVM-NEXT:    ret <2 x i32> [[ADD_I]]
  return vaba_u32(v1, v2, v3);
}

// LLVM-LABEL: @test_vaba_s8(
// CIR-LABEL: @vaba_s8(
int8x8_t test_vaba_s8(int8x8_t v1, int8x8_t v2, int8x8_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabd_s8
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> {{.*}} [[V2:%.*]], <8 x i8> {{.*}} [[V3:%.*]])
// LLVM:         [[VABD_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sabd.v8i8(<8 x i8> [[V2]], <8 x i8> [[V3]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <8 x i8> [[V1]], [[VABD_I]]
// LLVM-NEXT:    ret <8 x i8> [[ADD_I]]
  return vaba_s8(v1, v2, v3);
}

// LLVM-LABEL: @test_vaba_s16(
// CIR-LABEL: @vaba_s16(
int16x4_t test_vaba_s16(int16x4_t v1, int16x4_t v2, int16x4_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabd_s16
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> {{.*}} [[V2:%.*]], <4 x i16> {{.*}} [[V3:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[V3]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sabd.v4i16(<4 x i16> [[VABD_I]], <4 x i16> [[VABD1_I]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <4 x i16> [[V1]], [[VABD2_I]]
// LLVM-NEXT:    ret <4 x i16> [[ADD_I]]
  return vaba_s16(v1, v2, v3);
}

// LLVM-LABEL: @test_vaba_s32(
// CIR-LABEL: @vaba_s32(
int32x2_t test_vaba_s32(int32x2_t v1, int32x2_t v2, int32x2_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabd_s32
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> {{.*}} [[V2:%.*]], <2 x i32> {{.*}} [[V3:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[V3]] to <8 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sabd.v2i32(<2 x i32> [[VABD_I]], <2 x i32> [[VABD1_I]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <2 x i32> [[V1]], [[VABD2_I]]
// LLVM-NEXT:    ret <2 x i32> [[ADD_I]]
  return vaba_s32(v1, v2, v3);
}

// LLVM-LABEL: @test_vabaq_s8(
// CIR-LABEL: @vabaq_s8(
int8x16_t test_vabaq_s8(int8x16_t v1, int8x16_t v2, int8x16_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabdq_s8
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> {{.*}} [[V2:%.*]], <16 x i8> {{.*}} [[V3:%.*]])
// LLVM:         [[VABD_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.sabd.v16i8(<16 x i8> [[V2]], <16 x i8> [[V3]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <16 x i8> [[V1]], [[VABD_I]]
// LLVM-NEXT:    ret <16 x i8> [[ADD_I]]
  return vabaq_s8(v1, v2, v3);
}

// LLVM-LABEL: @test_vabaq_s16(
// CIR-LABEL: @vabaq_s16(
int16x8_t test_vabaq_s16(int16x8_t v1, int16x8_t v2, int16x8_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabdq_s16
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> {{.*}} [[V2:%.*]], <8 x i16> {{.*}} [[V3:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[V3]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sabd.v8i16(<8 x i16> [[VABD_I]], <8 x i16> [[VABD1_I]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <8 x i16> [[V1]], [[VABD2_I]]
// LLVM-NEXT:    ret <8 x i16> [[ADD_I]]
  return vabaq_s16(v1, v2, v3);
}

// LLVM-LABEL: @test_vabaq_s32(
// CIR-LABEL: @vabaq_s32(
int32x4_t test_vabaq_s32(int32x4_t v1, int32x4_t v2, int32x4_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabdq_s32
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> {{.*}} [[V2:%.*]], <4 x i32> {{.*}} [[V3:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[V3]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sabd.v4i32(<4 x i32> [[VABD_I]], <4 x i32> [[VABD1_I]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <4 x i32> [[V1]], [[VABD2_I]]
// LLVM-NEXT:    ret <4 x i32> [[ADD_I]]
  return vabaq_s32(v1, v2, v3);
}

// LLVM-LABEL: @test_vabaq_u8(
// CIR-LABEL: @vabaq_u8(
uint8x16_t test_vabaq_u8(uint8x16_t v1, uint8x16_t v2, uint8x16_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabdq_u8
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> {{.*}} [[V2:%.*]], <16 x i8> {{.*}} [[V3:%.*]])
// LLVM:         [[VABD_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.uabd.v16i8(<16 x i8> [[V2]], <16 x i8> [[V3]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <16 x i8> [[V1]], [[VABD_I]]
// LLVM-NEXT:    ret <16 x i8> [[ADD_I]]
  return vabaq_u8(v1, v2, v3);
}

// LLVM-LABEL: @test_vabaq_u16(
// CIR-LABEL: @vabaq_u16(
uint16x8_t test_vabaq_u16(uint16x8_t v1, uint16x8_t v2, uint16x8_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabdq_u16
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> {{.*}} [[V2:%.*]], <8 x i16> {{.*}} [[V3:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[V3]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.uabd.v8i16(<8 x i16> [[VABD_I]], <8 x i16> [[VABD1_I]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <8 x i16> [[V1]], [[VABD2_I]]
// LLVM-NEXT:    ret <8 x i16> [[ADD_I]]
  return vabaq_u16(v1, v2, v3);
}

// LLVM-LABEL: @test_vabaq_u32(
// CIR-LABEL: @vabaq_u32(
uint32x4_t test_vabaq_u32(uint32x4_t v1, uint32x4_t v2, uint32x4_t v3) {
// CIR: [[ABD:%.*]] = cir.call @vabdq_u32
// CIR: [[RES:%.*]] = cir.add {{.*}}, [[ABD]]

// LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> {{.*}} [[V2:%.*]], <4 x i32> {{.*}} [[V3:%.*]])
// LLVM:         [[TMP0:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[V3]] to <16 x i8>
// LLVM-NEXT:    [[VABD_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VABD1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VABD2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.uabd.v4i32(<4 x i32> [[VABD_I]], <4 x i32> [[VABD1_I]])
// LLVM-NEXT:    [[ADD_I:%.*]] = add <4 x i32> [[V1]], [[VABD2_I]]
// LLVM-NEXT:    ret <4 x i32> [[ADD_I]]
  return vabaq_u32(v1, v2, v3);
}

//===----------------------------------------------------------------------===//
// 2.1.1.7. Maximum
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#maximum
//===----------------------------------------------------------------------===//

// LLVM-LABEL: @test_vmax_s8
// CIR-LABEL: @vmax_s8(
int8x8_t test_vmax_s8(int8x8_t v1, int8x8_t v2) {
 // CIR: cir.call_llvm_intrinsic "smax" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

 // LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[VMAX_V_I:%.*]] = call <8 x i8> @llvm.smax.v8i8(<8 x i8> [[V1]], <8 x i8> [[V2]])
 // LLVM: ret <8 x i8> [[VMAX_V_I]]
 return vmax_s8(v1, v2);
}

// LLVM-LABEL: @test_vmax_s16
// CIR-LABEL: @vmax_s16(
int16x4_t test_vmax_s16(int16x4_t v1, int16x4_t v2) {
 // CIR: cir.call_llvm_intrinsic "smax" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

 // LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[V1]] to <8 x i8>
 // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
 // LLVM: [[VMAX_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
 // LLVM: [[VMAX_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
 // LLVM: [[VMAX_V2_I:%.*]] = call <4 x i16> @llvm.smax.v4i16(<4 x i16> [[VMAX_V_I]], <4 x i16> [[VMAX_V1_I]])
 // LLVM: ret <4 x i16> [[VMAX_V2_I]]
 return vmax_s16(v1, v2);
}

// LLVM-LABEL: @test_vmax_s32
// CIR-LABEL: @vmax_s32(
int32x2_t test_vmax_s32(int32x2_t v1, int32x2_t v2) {
 // CIR: cir.call_llvm_intrinsic "smax" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

 // LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[V1]] to <8 x i8>
 // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
 // LLVM: [[VMAX_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
 // LLVM: [[VMAX_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
 // LLVM: [[VMAX_V2_I:%.*]] = call <2 x i32> @llvm.smax.v2i32(<2 x i32> [[VMAX_V_I]], <2 x i32> [[VMAX_V1_I]])
 // LLVM: ret <2 x i32> [[VMAX_V2_I]]
 return vmax_s32(v1, v2);
}

// LLVM-LABEL: @test_vmax_u8
// CIR-LABEL: @vmax_u8(
uint8x8_t test_vmax_u8(uint8x8_t v1, uint8x8_t v2) {
 // CIR: cir.call_llvm_intrinsic "umax" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

 // LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[VMAX_V_I:%.*]] = call <8 x i8> @llvm.umax.v8i8(<8 x i8> [[V1]], <8 x i8> [[V2]])
 // LLVM: ret <8 x i8> [[VMAX_V_I]]
 return vmax_u8(v1, v2);
}

// LLVM-LABEL: @test_vmax_u16
// CIR-LABEL: @vmax_u16(
uint16x4_t test_vmax_u16(uint16x4_t v1, uint16x4_t v2) {
 // CIR: cir.call_llvm_intrinsic "umax" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

 // LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[V1]] to <8 x i8>
 // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
 // LLVM: [[VMAX_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
 // LLVM: [[VMAX_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
 // LLVM: [[VMAX_V2_I:%.*]] = call <4 x i16> @llvm.umax.v4i16(<4 x i16> [[VMAX_V_I]], <4 x i16> [[VMAX_V1_I]])
 // LLVM: ret <4 x i16> [[VMAX_V2_I]]
 return vmax_u16(v1, v2);
}

// LLVM-LABEL: @test_vmax_u32
// CIR-LABEL: @vmax_u32(
uint32x2_t test_vmax_u32(uint32x2_t v1, uint32x2_t v2) {
 // CIR: cir.call_llvm_intrinsic "umax" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

 // LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[V1]] to <8 x i8>
 // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
 // LLVM: [[VMAX_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
 // LLVM: [[VMAX_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
 // LLVM: [[VMAX_V2_I:%.*]] = call <2 x i32> @llvm.umax.v2i32(<2 x i32> [[VMAX_V_I]], <2 x i32> [[VMAX_V1_I]])
 // LLVM: ret <2 x i32> [[VMAX_V2_I]]
 return vmax_u32(v1, v2);
}

// LLVM-LABEL: @test_vmaxq_s8
// CIR-LABEL: @vmaxq_s8(
int8x16_t test_vmaxq_s8(int8x16_t v1, int8x16_t v2) {
 // CIR: cir.call_llvm_intrinsic "smax" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

 // LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[VMAXQ_V_I:%.*]] = call <16 x i8> @llvm.smax.v16i8(<16 x i8> [[V1]], <16 x i8> [[V2]])
 // LLVM: ret <16 x i8> [[VMAXQ_V_I]]
 return vmaxq_s8(v1, v2);
}

// LLVM-LABEL: @test_vmaxq_s16
// CIR-LABEL: @vmaxq_s16(
int16x8_t test_vmaxq_s16(int16x8_t v1, int16x8_t v2) {
 // CIR: cir.call_llvm_intrinsic "smax" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

 // LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[V1]] to <16 x i8>
 // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
 // LLVM: [[VMAXQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
 // LLVM: [[VMAXQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
 // LLVM: [[VMAXQ_V2_I:%.*]] = call <8 x i16> @llvm.smax.v8i16(<8 x i16> [[VMAXQ_V_I]], <8 x i16> [[VMAXQ_V1_I]])
 // LLVM: ret <8 x i16> [[VMAXQ_V2_I]]
 return vmaxq_s16(v1, v2);
}

// LLVM-LABEL: @test_vmaxq_s32
// CIR-LABEL: @vmaxq_s32(
int32x4_t test_vmaxq_s32(int32x4_t v1, int32x4_t v2) {
 // CIR: cir.call_llvm_intrinsic "smax" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

 // LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[V1]] to <16 x i8>
 // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
 // LLVM: [[VMAXQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
 // LLVM: [[VMAXQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
 // LLVM: [[VMAXQ_V2_I:%.*]] = call <4 x i32> @llvm.smax.v4i32(<4 x i32> [[VMAXQ_V_I]], <4 x i32> [[VMAXQ_V1_I]])
 // LLVM: ret <4 x i32> [[VMAXQ_V2_I]]
 return vmaxq_s32(v1, v2);
}

// LLVM-LABEL: @test_vmaxq_u8
// CIR-LABEL: @vmaxq_u8(
uint8x16_t test_vmaxq_u8(uint8x16_t v1, uint8x16_t v2) {
 // CIR: cir.call_llvm_intrinsic "umax" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

 // LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[VMAXQ_V_I:%.*]] = call <16 x i8> @llvm.umax.v16i8(<16 x i8> [[V1]], <16 x i8> [[V2]])
 // LLVM: ret <16 x i8> [[VMAXQ_V_I]]
 return vmaxq_u8(v1, v2);
}

// LLVM-LABEL: @test_vmaxq_u16
// CIR-LABEL: @vmaxq_u16(
uint16x8_t test_vmaxq_u16(uint16x8_t v1, uint16x8_t v2) {
 // CIR: cir.call_llvm_intrinsic "umax" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

 // LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[V1]] to <16 x i8>
 // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
 // LLVM: [[VMAXQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
 // LLVM: [[VMAXQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
 // LLVM: [[VMAXQ_V2_I:%.*]] = call <8 x i16> @llvm.umax.v8i16(<8 x i16> [[VMAXQ_V_I]], <8 x i16> [[VMAXQ_V1_I]])
 // LLVM: ret <8 x i16> [[VMAXQ_V2_I]]
 return vmaxq_u16(v1, v2);
}

// LLVM-LABEL: @test_vmaxq_u32
// CIR-LABEL: @vmaxq_u32
uint32x4_t test_vmaxq_u32(uint32x4_t v1, uint32x4_t v2) {
 // CIR: cir.call_llvm_intrinsic "umax" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

 // LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[V1]] to <16 x i8>
 // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
 // LLVM: [[VMAXQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
 // LLVM: [[VMAXQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
 // LLVM: [[VMAXQ_V2_I:%.*]] = call <4 x i32> @llvm.umax.v4i32(<4 x i32> [[VMAXQ_V_I]], <4 x i32> [[VMAXQ_V1_I]])
 // LLVM: ret <4 x i32> [[VMAXQ_V2_I]]
 return vmaxq_u32(v1, v2);
}

// LLVM-LABEL: @test_vmax_f32
// CIR-LABEL: @vmax_f32
float32x2_t test_vmax_f32(float32x2_t v1, float32x2_t v2) {
 // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmax" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

 // LLVM-SAME: <2 x float> {{.*}} [[V1:%.*]], <2 x float> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <2 x float> [[V1]] to <2 x i32>
 // LLVM: [[TMP1:%.*]] = bitcast <2 x float> [[V2]] to <2 x i32>
 // LLVM: [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
 // LLVM: [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
 // LLVM: [[VMAX_V_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
 // LLVM: [[VMAX_V1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
 // LLVM: [[VMAX_V2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fmax.v2f32(<2 x float> [[VMAX_V_I]], <2 x float> [[VMAX_V1_I]])
 // LLVM: ret <2 x float> [[VMAX_V2_I]]
 return vmax_f32(v1, v2);
}

// LLVM-LABEL: @test_vmax_f64
// CIR-LABEL: @vmax_f64
float64x1_t test_vmax_f64(float64x1_t v1, float64x1_t v2) {
 // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmax" %{{.*}}, %{{.*}} : (!cir.vector<1 x !cir.double>, !cir.vector<1 x !cir.double>) -> !cir.vector<1 x !cir.double>

 // LLVM-SAME: <1 x double> {{.*}} [[V1:%.*]], <1 x double> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[VMAX_V_I:%.*]] = call <1 x double> @llvm.aarch64.neon.fmax.v1f64(<1 x double> {{.*}}, <1 x double> {{.*}})
 // LLVM: ret <1 x double> [[VMAX_V_I]]
 return vmax_f64(v1, v2);
}

// LLVM-LABEL: @test_vmaxq_f32
// CIR-LABEL: @vmaxq_f32
float32x4_t test_vmaxq_f32(float32x4_t v1, float32x4_t v2) {
 // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmax" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

 // LLVM-SAME: <4 x float> {{.*}} [[V1:%.*]], <4 x float> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <4 x float> [[V1]] to <4 x i32>
 // LLVM: [[TMP1:%.*]] = bitcast <4 x float> [[V2]] to <4 x i32>
 // LLVM: [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
 // LLVM: [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
 // LLVM: [[VMAXQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
 // LLVM: [[VMAXQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
 // LLVM: [[VMAXQ_V2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.fmax.v4f32(<4 x float> [[VMAXQ_V_I]], <4 x float> [[VMAXQ_V1_I]])
 // LLVM: ret <4 x float> [[VMAXQ_V2_I]]
 return vmaxq_f32(v1, v2);
}

// LLVM-LABEL: @test_vmaxq_f64
// CIR-LABEL: @vmaxq_f64
float64x2_t test_vmaxq_f64(float64x2_t v1, float64x2_t v2) {
 // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmax" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

 // LLVM-SAME: <2 x double> {{.*}} [[V1:%.*]], <2 x double> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <2 x double> [[V1]] to <2 x i64>
 // LLVM: [[TMP1:%.*]] = bitcast <2 x double> [[V2]] to <2 x i64>
 // LLVM: [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
 // LLVM: [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
 // LLVM: [[VMAXQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
 // LLVM: [[VMAXQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
 // LLVM: [[VMAXQ_V2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.fmax.v2f64(<2 x double> [[VMAXQ_V_I]], <2 x double> [[VMAXQ_V1_I]])
 // LLVM: ret <2 x double> [[VMAXQ_V2_I]]
 return vmaxq_f64(v1, v2);
}

// LLVM-LABEL: @test_vmaxnm_f32
// CIR-LABEL: @vmaxnm_f32
float32x2_t test_vmaxnm_f32(float32x2_t v1, float32x2_t v2) {
 // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxnm" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

 // LLVM-SAME: <2 x float> {{.*}} [[V1:%.*]], <2 x float> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <2 x float> [[V1]] to <2 x i32>
 // LLVM: [[TMP1:%.*]] = bitcast <2 x float> [[V2]] to <2 x i32>
 // LLVM: [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
 // LLVM: [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
 // LLVM: [[VMAXNM_V_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
 // LLVM: [[VMAXNM_V1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
 // LLVM: [[VMAXNM_V2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fmaxnm.v2f32(<2 x float> [[VMAXNM_V_I]], <2 x float> [[VMAXNM_V1_I]])
 // LLVM: ret <2 x float> [[VMAXNM_V2_I]]
 return vmaxnm_f32(v1, v2);
}

// LLVM-LABEL: @test_vmaxnm_f64
// CIR-LABEL: @vmaxnm_f64
float64x1_t test_vmaxnm_f64(float64x1_t v1, float64x1_t v2) {
 // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxnm" %{{.*}}, %{{.*}} : (!cir.vector<1 x !cir.double>, !cir.vector<1 x !cir.double>) -> !cir.vector<1 x !cir.double>

 // LLVM-SAME: <1 x double> {{.*}} [[V1:%.*]], <1 x double> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[VMAXNM_V_I:%.*]] = call <1 x double> @llvm.aarch64.neon.fmaxnm.v1f64(<1 x double> {{.*}}, <1 x double> {{.*}})
 // LLVM: ret <1 x double> [[VMAXNM_V_I]]
 return vmaxnm_f64(v1, v2);
}

// LLVM-LABEL: @test_vmaxnmq_f32
// CIR-LABEL: @vmaxnmq_f32
float32x4_t test_vmaxnmq_f32(float32x4_t v1, float32x4_t v2) {
 // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxnm" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

 // LLVM-SAME: <4 x float> {{.*}} [[V1:%.*]], <4 x float> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <4 x float> [[V1]] to <4 x i32>
 // LLVM: [[TMP1:%.*]] = bitcast <4 x float> [[V2]] to <4 x i32>
 // LLVM: [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
 // LLVM: [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
 // LLVM: [[VMAXNMQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
 // LLVM: [[VMAXNMQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
 // LLVM: [[VMAXNMQ_V2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.fmaxnm.v4f32(<4 x float> [[VMAXNMQ_V_I]], <4 x float> [[VMAXNMQ_V1_I]])
 // LLVM: ret <4 x float> [[VMAXNMQ_V2_I]]
 return vmaxnmq_f32(v1, v2);
}

// LLVM-LABEL: @test_vmaxnmq_f64
// CIR-LABEL: @vmaxnmq_f64
float64x2_t test_vmaxnmq_f64(float64x2_t v1, float64x2_t v2) {
 // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxnm" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

 // LLVM-SAME: <2 x double> {{.*}} [[V1:%.*]], <2 x double> noundef [[V2:%.*]]) {{.*}} {
 // LLVM: [[TMP0:%.*]] = bitcast <2 x double> [[V1]] to <2 x i64>
 // LLVM: [[TMP1:%.*]] = bitcast <2 x double> [[V2]] to <2 x i64>
 // LLVM: [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
 // LLVM: [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
 // LLVM: [[VMAXNMQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
 // LLVM: [[VMAXNMQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
 // LLVM: [[VMAXNMQ_V2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.fmaxnm.v2f64(<2 x double> [[VMAXNMQ_V_I]], <2 x double> [[VMAXNMQ_V1_I]])
 // LLVM: ret <2 x double> [[VMAXNMQ_V2_I]]
 return vmaxnmq_f64(v1, v2);
}

//===----------------------------------------------------------------------===//
// 2.1.1.11. Square root
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#square-root
//===----------------------------------------------------------------------===//

// LLVM-LABEL: @test_vsqrt_f32(
// CIR-LABEL: @vsqrt_f32(
float32x2_t test_vsqrt_f32(float32x2_t a) {
// CIR: cir.sqrt %{{.*}} : !cir.vector<2 x !cir.float>

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM-NEXT:    [[VSQRT_I:%.*]] = call <2 x float> @llvm.sqrt.v2f32(<2 x float> [[TMP2]])
// LLVM-NEXT:    ret <2 x float> [[VSQRT_I]]
  return vsqrt_f32(a);
}

// LLVM-LABEL: @test_vsqrtq_f32(
// CIR-LABEL: @vsqrtq_f32(
float32x4_t test_vsqrtq_f32(float32x4_t a) {
// CIR: cir.sqrt %{{.*}} : !cir.vector<4 x !cir.float>

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM-NEXT:    [[VSQRT_I:%.*]] = call <4 x float> @llvm.sqrt.v4f32(<4 x float> [[TMP2]])
// LLVM-NEXT:    ret <4 x float> [[VSQRT_I]]
  return vsqrtq_f32(a);
}

// LLVM-LABEL: @test_vsqrt_f64(
// CIR-LABEL: @vsqrt_f64(
float64x1_t test_vsqrt_f64(float64x1_t a) {
// CIR: cir.sqrt %{{.*}} : !cir.vector<1 x !cir.double>

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM-NEXT:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM-NEXT:    [[VSQRT_I:%.*]] = call <1 x double> @llvm.sqrt.v1f64(<1 x double> [[TMP2]])
// LLVM-NEXT:    ret <1 x double> [[VSQRT_I]]
  return vsqrt_f64(a);
}

// LLVM-LABEL: @test_vsqrtq_f64(
// CIR-LABEL: @vsqrtq_f64(
float64x2_t test_vsqrtq_f64(float64x2_t a) {
// CIR: cir.sqrt %{{.*}} : !cir.vector<2 x !cir.double>

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM-NEXT:    [[VSQRT_I:%.*]] = call <2 x double> @llvm.sqrt.v2f64(<2 x double> [[TMP2]])
// LLVM-NEXT:    ret <2 x double> [[VSQRT_I]]
  return vsqrtq_f64(a);
}

//===------------------------------------------------------===//
// 2.1.1.2.8. Widening Multiplication
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vmull_s8(
// CIR-LABEL: @vmull_s8(
int16x8_t test_vmull_s8(int8x8_t a, int8x8_t b) {
 // CIR: cir.call_llvm_intrinsic "aarch64.neon.smull" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VMULL_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.smull.v8i16(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM-NEXT:    ret <8 x i16> [[VMULL_I]]
  return vmull_s8(a, b);
}

// LLVM-LABEL: @test_vmull_s16(
// CIR-LABEL: @vmull_s16(
int32x4_t test_vmull_s16(int16x4_t a, int16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.smull" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VMULL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VMULL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VMULL2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.smull.v4i32(<4 x i16> [[VMULL_I]], <4 x i16> [[VMULL1_I]])
// LLVM-NEXT:    ret <4 x i32> [[VMULL2_I]]
  return vmull_s16(a, b);
}

// LLVM-LABEL: @test_vmull_s32(
// CIR-LABEL: @vmull_s32(
int64x2_t test_vmull_s32(int32x2_t a, int32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.smull" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VMULL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VMULL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VMULL2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.smull.v2i64(<2 x i32> [[VMULL_I]], <2 x i32> [[VMULL1_I]])
// LLVM-NEXT:    ret <2 x i64> [[VMULL2_I]]
 return vmull_s32(a, b);
}

// LLVM-LABEL: @test_vmull_u8(
// CIR-LABEL: @vmull_u8(
uint16x8_t test_vmull_u8(uint8x8_t a, uint8x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.umull" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VMULL_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.umull.v8i16(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM-NEXT:    ret <8 x i16> [[VMULL_I]]
  return vmull_u8(a, b);
}

// LLVM-LABEL: @test_vmull_u16(
// CIR-LABEL: @vmull_u16(
uint32x4_t test_vmull_u16(uint16x4_t a, uint16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.umull" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VMULL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VMULL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VMULL2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.umull.v4i32(<4 x i16> [[VMULL_I]], <4 x i16> [[VMULL1_I]])
// LLVM-NEXT:    ret <4 x i32> [[VMULL2_I]]
  return vmull_u16(a, b);
}

// LLVM-LABEL: @test_vmull_u32(
// CIR-LABEL: @vmull_u32(
uint64x2_t test_vmull_u32(uint32x2_t a, uint32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.umull" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u64i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VMULL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VMULL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VMULL2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.umull.v2i64(<2 x i32> [[VMULL_I]], <2 x i32> [[VMULL1_I]])
// LLVM-NEXT:    ret <2 x i64> [[VMULL2_I]]
  return vmull_u32(a, b);
}

// LLVM-LABEL: @test_vmull_high_s8(
// CIR-LABEL: @vmull_high_s8(
int16x8_t test_vmull_high_s8(int8x16_t a, int8x16_t b) {
// CIR: [[HIGH_A:%.*]] = cir.call @vget_high_s8
// CIR: [[HIGH_B:%.*]] = cir.call @vget_high_s8
// CIR: cir.call @vmull_s8([[HIGH_A]], [[HIGH_B]])

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[SHUFFLE_I5_I:%.*]] = shufflevector <16 x i8> [[A]], <16 x i8> [[A]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM-NEXT:    [[SHUFFLE_I_I:%.*]] = shufflevector <16 x i8> [[B]], <16 x i8> [[B]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM-NEXT:    [[VMULL_I_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.smull.v8i16(<8 x i8> [[SHUFFLE_I5_I]], <8 x i8> [[SHUFFLE_I_I]])
// LLVM-NEXT:    ret <8 x i16> [[VMULL_I_I]]
  return vmull_high_s8(a, b);
}

// LLVM-LABEL: @test_vmull_high_s16(
// CIR-LABEL: @vmull_high_s16(
int32x4_t test_vmull_high_s16(int16x8_t a, int16x8_t b) {
// CIR: [[HIGH_A:%.*]] = cir.call @vget_high_s16
// CIR: [[HIGH_B:%.*]] = cir.call @vget_high_s16
// CIR: {{%.*}} = cir.call @vmull_s16([[HIGH_A]], [[HIGH_B]])

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[SHUFFLE_I5_I:%.*]] = shufflevector <8 x i16> [[A]], <8 x i16> [[A]], <4 x i32> <i32 4, i32 5, i32 6, i32 7>
// LLVM-NEXT:    [[SHUFFLE_I_I:%.*]] = shufflevector <8 x i16> [[B]], <8 x i16> [[B]], <4 x i32> <i32 4, i32 5, i32 6, i32 7>
// LLVM-NEXT:    [[TMP0:%.*]] = bitcast <4 x i16> [[SHUFFLE_I5_I]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[SHUFFLE_I_I]] to <8 x i8>
// LLVM-NEXT:    [[VMULL_I_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VMULL1_I_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VMULL2_I_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.smull.v4i32(<4 x i16> [[VMULL_I_I]], <4 x i16> [[VMULL1_I_I]])
// LLVM-NEXT:    ret <4 x i32> [[VMULL2_I_I]]
  return vmull_high_s16(a, b);
}

// LLVM-LABEL: @test_vmull_high_s32(
// CIR-LABEL: @vmull_high_s32(
int64x2_t test_vmull_high_s32(int32x4_t a, int32x4_t b) {
// CIR: [[HIGH_A:%.*]] = cir.call @vget_high_s32
// CIR: [[HIGH_B:%.*]] = cir.call @vget_high_s32
// CIR: {{%.*}} = cir.call @vmull_s32([[HIGH_A]], [[HIGH_B]])

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[SHUFFLE_I5_I:%.*]] = shufflevector <4 x i32> [[A]], <4 x i32> [[A]], <2 x i32> <i32 2, i32 3>
// LLVM-NEXT:    [[SHUFFLE_I_I:%.*]] = shufflevector <4 x i32> [[B]], <4 x i32> [[B]], <2 x i32> <i32 2, i32 3>
// LLVM-NEXT:    [[TMP0:%.*]] = bitcast <2 x i32> [[SHUFFLE_I5_I]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[SHUFFLE_I_I]] to <8 x i8>
// LLVM-NEXT:    [[VMULL_I_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VMULL1_I_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VMULL2_I_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.smull.v2i64(<2 x i32> [[VMULL_I_I]], <2 x i32> [[VMULL1_I_I]])
// LLVM-NEXT:    ret <2 x i64> [[VMULL2_I_I]]
  return vmull_high_s32(a, b);
}

// LLVM-LABEL: @test_vmull_high_u8(
// CIR-LABEL: @vmull_high_u8(
uint16x8_t test_vmull_high_u8(uint8x16_t a, uint8x16_t b) {
// CIR: [[HIGH_A:%.*]] = cir.call @vget_high_u8
// CIR: [[HIGH_B:%.*]] = cir.call @vget_high_u8
// CIR: {{%.*}} = cir.call @vmull_u8([[HIGH_A]], [[HIGH_B]])

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[SHUFFLE_I5_I:%.*]] = shufflevector <16 x i8> [[A]], <16 x i8> [[A]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM-NEXT:    [[SHUFFLE_I_I:%.*]] = shufflevector <16 x i8> [[B]], <16 x i8> [[B]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM-NEXT:    [[VMULL_I_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.umull.v8i16(<8 x i8> [[SHUFFLE_I5_I]], <8 x i8> [[SHUFFLE_I_I]])
// LLVM-NEXT:    ret <8 x i16> [[VMULL_I_I]]
  return vmull_high_u8(a, b);
}

// LLVM-LABEL: @test_vmull_high_u16(
// CIR-LABEL: @vmull_high_u16(
uint32x4_t test_vmull_high_u16(uint16x8_t a, uint16x8_t b) {
// CIR: [[HIGH_A:%.*]] = cir.call @vget_high_u16
// CIR: [[HIGH_B:%.*]] = cir.call @vget_high_u16
// CIR: {{%.*}} = cir.call @vmull_u16([[HIGH_A]], [[HIGH_B]])

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[SHUFFLE_I5_I:%.*]] = shufflevector <8 x i16> [[A]], <8 x i16> [[A]], <4 x i32> <i32 4, i32 5, i32 6, i32 7>
// LLVM-NEXT:    [[SHUFFLE_I_I:%.*]] = shufflevector <8 x i16> [[B]], <8 x i16> [[B]], <4 x i32> <i32 4, i32 5, i32 6, i32 7>
// LLVM-NEXT:    [[TMP0:%.*]] = bitcast <4 x i16> [[SHUFFLE_I5_I]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[SHUFFLE_I_I]] to <8 x i8>
// LLVM-NEXT:    [[VMULL_I_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VMULL1_I_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VMULL2_I_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.umull.v4i32(<4 x i16> [[VMULL_I_I]], <4 x i16> [[VMULL1_I_I]])
// LLVM-NEXT:    ret <4 x i32> [[VMULL2_I_I]]
  return vmull_high_u16(a, b);
}

// LLVM-LABEL: @test_vmull_high_u32(
// CIR-LABEL: @vmull_high_u32(
uint64x2_t test_vmull_high_u32(uint32x4_t a, uint32x4_t b) {
// CIR: [[HIGH_A:%.*]] = cir.call @vget_high_u32
// CIR: [[HIGH_B:%.*]] = cir.call @vget_high_u32
// CIR: {{%.*}} = cir.call @vmull_u32([[HIGH_A]], [[HIGH_B]])

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[SHUFFLE_I5_I:%.*]] = shufflevector <4 x i32> [[A]], <4 x i32> [[A]], <2 x i32> <i32 2, i32 3>
// LLVM-NEXT:    [[SHUFFLE_I_I:%.*]] = shufflevector <4 x i32> [[B]], <4 x i32> [[B]], <2 x i32> <i32 2, i32 3>
// LLVM-NEXT:    [[TMP0:%.*]] = bitcast <2 x i32> [[SHUFFLE_I5_I]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[SHUFFLE_I_I]] to <8 x i8>
// LLVM-NEXT:    [[VMULL_I_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VMULL1_I_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VMULL2_I_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.umull.v2i64(<2 x i32> [[VMULL_I_I]], <2 x i32> [[VMULL1_I_I]])
// LLVM-NEXT:    ret <2 x i64> [[VMULL2_I_I]]
  return vmull_high_u32(a, b);
}

//===------------------------------------------------------===//
// 2.1.1.3.1. Polynomial Multiply
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vmul_p8(
// CIR-LABEL: @vmul_p8(
poly8x8_t test_vmul_p8(poly8x8_t v1, poly8x8_t v2) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.pmul" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> {{.*}} [[V2:%.*]])
// LLVM:    [[VMUL_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.pmul.v8i8(<8 x i8> [[V1]], <8 x i8> [[V2]])
// LLVM-NEXT:    ret <8 x i8> [[VMUL_V_I]]
  return vmul_p8(v1, v2);
}

// LLVM-LABEL: @test_vmulq_p8(
// CIR-LABEL: @vmulq_p8(
poly8x16_t test_vmulq_p8(poly8x16_t v1, poly8x16_t v2) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.pmul" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> {{.*}} [[V2:%.*]])
// LLVM:    [[VMULQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.pmul.v16i8(<16 x i8> [[V1]], <16 x i8> [[V2]])
// LLVM-NEXT:    ret <16 x i8> [[VMULQ_V_I]]
  return vmulq_p8(v1, v2);
}

// LLVM-LABEL: @test_vmull_p8(
// CIR-LABEL: @vmull_p8(
poly16x8_t test_vmull_p8(poly8x8_t a, poly8x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.pmull" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VMULL_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.pmull.v8i16(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM-NEXT:    ret <8 x i16> [[VMULL_I]]
  return vmull_p8(a, b);
}

// LLVM-LABEL: @test_vmull_high_p8(
// CIR-LABEL: @vmull_high_p8(
poly16x8_t test_vmull_high_p8(poly8x16_t a, poly8x16_t b) {
// CIR: [[HIGH_A:%.*]] = cir.call @vget_high_p8
// CIR: [[HIGH_B:%.*]] = cir.call @vget_high_p8
// CIR: {{%.*}} = cir.call @vmull_p8([[HIGH_A]], [[HIGH_B]])

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[SHUFFLE_I5:%.*]] = shufflevector <16 x i8> [[A]], <16 x i8> [[A]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM-NEXT:    [[SHUFFLE_I:%.*]] = shufflevector <16 x i8> [[B]], <16 x i8> [[B]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM-NEXT:    [[VMULL_I_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.pmull.v8i16(<8 x i8> [[SHUFFLE_I5]], <8 x i8> [[SHUFFLE_I]])
// LLVM-NEXT:    ret <8 x i16> [[VMULL_I_I]]
  return vmull_high_p8(a, b);
}

//===----------------------------------------------------------------------===//
// 2.1.8 Minimum
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#minimum
//===----------------------------------------------------------------------===//

// LLVM-LABEL: @test_vmin_s8
// CIR-LABEL: @vmin_s8(
int8x8_t test_vmin_s8(int8x8_t v1, int8x8_t v2) {
  // CIR: cir.call_llvm_intrinsic "smin" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[VMIN_V_I:%.*]] = call <8 x i8> @llvm.smin.v8i8(<8 x i8> [[V1]], <8 x i8> [[V2]])
  // LLVM:    ret <8 x i8> [[VMIN_V_I]]
  return vmin_s8(v1, v2);
}

// LLVM-LABEL: @test_vmin_s16
// CIR-LABEL: @vmin_s16(
int16x4_t test_vmin_s16(int16x4_t v1, int16x4_t v2) {
  // CIR: cir.call_llvm_intrinsic "smin" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[V1]] to <8 x i8>
  // LLVM:    [[TMP1:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
  // LLVM:    [[VMIN_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM:    [[VMIN_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM:    [[VMIN_V2_I:%.*]] = call <4 x i16> @llvm.smin.v4i16(<4 x i16> [[VMIN_V_I]], <4 x i16> [[VMIN_V1_I]])
  // LLVM:    ret <4 x i16> [[VMIN_V2_I]]
  return vmin_s16(v1, v2);
}

// LLVM-LABEL: @test_vmin_s32
// CIR-LABEL: @vmin_s32(
int32x2_t test_vmin_s32(int32x2_t v1, int32x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "smin" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[V1]] to <8 x i8>
  // LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
  // LLVM:    [[VMIN_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM:    [[VMIN_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM:    [[VMIN_V2_I:%.*]] = call <2 x i32> @llvm.smin.v2i32(<2 x i32> [[VMIN_V_I]], <2 x i32> [[VMIN_V1_I]])
  // LLVM:    ret <2 x i32> [[VMIN_V2_I]]
  return vmin_s32(v1, v2);
}

// LLVM-LABEL: @test_vmin_u8
// CIR-LABEL: @vmin_u8(
uint8x8_t test_vmin_u8(uint8x8_t v1, uint8x8_t v2) {
  // CIR: cir.call_llvm_intrinsic "umin" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[VMIN_V_I:%.*]] = call <8 x i8> @llvm.umin.v8i8(<8 x i8> [[V1]], <8 x i8> [[V2]])
  // LLVM:    ret <8 x i8> [[VMIN_V_I]]
  return vmin_u8(v1, v2);
}

// LLVM-LABEL: @test_vmin_u16
// CIR-LABEL: @vmin_u16(
uint16x4_t test_vmin_u16(uint16x4_t v1, uint16x4_t v2) {
  // CIR: cir.call_llvm_intrinsic "umin" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[V1]] to <8 x i8>
  // LLVM:    [[TMP1:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
  // LLVM:    [[VMIN_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM:    [[VMIN_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM:    [[VMIN_V2_I:%.*]] = call <4 x i16> @llvm.umin.v4i16(<4 x i16> [[VMIN_V_I]], <4 x i16> [[VMIN_V1_I]])
  // LLVM:    ret <4 x i16> [[VMIN_V2_I]]
  return vmin_u16(v1, v2);
}

// LLVM-LABEL: @test_vmin_u32
// CIR-LABEL: @vmin_u32(
uint32x2_t test_vmin_u32(uint32x2_t v1, uint32x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "umin" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[V1]] to <8 x i8>
  // LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
  // LLVM:    [[VMIN_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM:    [[VMIN_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM:    [[VMIN_V2_I:%.*]] = call <2 x i32> @llvm.umin.v2i32(<2 x i32> [[VMIN_V_I]], <2 x i32> [[VMIN_V1_I]])
  // LLVM:    ret <2 x i32> [[VMIN_V2_I]]
  return vmin_u32(v1, v2);
}

// LLVM-LABEL: @test_vminq_s8
// CIR-LABEL: @vminq_s8(
int8x16_t test_vminq_s8(int8x16_t v1, int8x16_t v2) {
  // CIR: cir.call_llvm_intrinsic "smin" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[VMINQ_V_I:%.*]] = call <16 x i8> @llvm.smin.v16i8(<16 x i8> [[V1]], <16 x i8> [[V2]])
  // LLVM:    ret <16 x i8> [[VMINQ_V_I]]
  return vminq_s8(v1, v2);
}

// LLVM-LABEL: @test_vminq_s16
// CIR-LABEL: @vminq_s16(
int16x8_t test_vminq_s16(int16x8_t v1, int16x8_t v2) {
  // CIR: cir.call_llvm_intrinsic "smin" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[V1]] to <16 x i8>
  // LLVM:    [[TMP1:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
  // LLVM:    [[VMINQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM:    [[VMINQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM:    [[VMINQ_V2_I:%.*]] = call <8 x i16> @llvm.smin.v8i16(<8 x i16> [[VMINQ_V_I]], <8 x i16> [[VMINQ_V1_I]])
  // LLVM:    ret <8 x i16> [[VMINQ_V2_I]]
  return vminq_s16(v1, v2);
}

// LLVM-LABEL: @test_vminq_s32
// CIR-LABEL: @vminq_s32(
int32x4_t test_vminq_s32(int32x4_t v1, int32x4_t v2) {
  // CIR: cir.call_llvm_intrinsic "smin" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[V1]] to <16 x i8>
  // LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
  // LLVM:    [[VMINQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM:    [[VMINQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM:    [[VMINQ_V2_I:%.*]] = call <4 x i32> @llvm.smin.v4i32(<4 x i32> [[VMINQ_V_I]], <4 x i32> [[VMINQ_V1_I]])
  // LLVM:    ret <4 x i32> [[VMINQ_V2_I]]
  return vminq_s32(v1, v2);
}

// LLVM-LABEL: @test_vminq_u8
// CIR-LABEL: @vminq_u8(
uint8x16_t test_vminq_u8(uint8x16_t v1, uint8x16_t v2) {
  // CIR: cir.call_llvm_intrinsic "umin" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[VMINQ_V_I:%.*]] = call <16 x i8> @llvm.umin.v16i8(<16 x i8> [[V1]], <16 x i8> [[V2]])
  // LLVM:    ret <16 x i8> [[VMINQ_V_I]]
  return vminq_u8(v1, v2);
}

// LLVM-LABEL: @test_vminq_u16
// CIR-LABEL: @vminq_u16(
uint16x8_t test_vminq_u16(uint16x8_t v1, uint16x8_t v2) {
  // CIR: cir.call_llvm_intrinsic "umin" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[V1]] to <16 x i8>
  // LLVM:    [[TMP1:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
  // LLVM:    [[VMINQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM:    [[VMINQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM:    [[VMINQ_V2_I:%.*]] = call <8 x i16> @llvm.umin.v8i16(<8 x i16> [[VMINQ_V_I]], <8 x i16> [[VMINQ_V1_I]])
  // LLVM:    ret <8 x i16> [[VMINQ_V2_I]]

  return vminq_u16(v1, v2);
}

// LLVM-LABEL: @test_vminq_u32
// CIR-LABEL: @vminq_u32
uint32x4_t test_vminq_u32(uint32x4_t v1, uint32x4_t v2) {
  // CIR: cir.call_llvm_intrinsic "umin" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[V1]] to <16 x i8>
  // LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
  // LLVM:    [[VMINQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM:    [[VMINQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM:    [[VMINQ_V2_I:%.*]] = call <4 x i32> @llvm.umin.v4i32(<4 x i32> [[VMINQ_V_I]], <4 x i32> [[VMINQ_V1_I]])
  // LLVM:    ret <4 x i32> [[VMINQ_V2_I]]
  return vminq_u32(v1, v2);
}

// LLVM-LABEL: @test_vmin_f32
// CIR-LABEL: @vmin_f32
float32x2_t test_vmin_f32(float32x2_t v1, float32x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmin" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x float> {{.*}} [[V1:%.*]], <2 x float> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[V1]] to <2 x i32>
  // LLVM:    [[TMP1:%.*]] = bitcast <2 x float> [[V2]] to <2 x i32>
  // LLVM:    [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
  // LLVM:    [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
  // LLVM:    [[VMIN_V_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
  // LLVM:    [[VMIN_V1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
  // LLVM:    [[VMIN_V2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fmin.v2f32(<2 x float> [[VMIN_V_I]], <2 x float> [[VMIN_V1_I]])
  // LLVM:    ret <2 x float> [[VMIN_V2_I]]
  return vmin_f32(v1, v2);
}

// LLVM-LABEL: @test_vmin_f64
// CIR-LABEL: @vmin_f64
float64x1_t test_vmin_f64(float64x1_t v1, float64x1_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmin" %{{.*}}, %{{.*}} : (!cir.vector<1 x !cir.double>, !cir.vector<1 x !cir.double>) -> !cir.vector<1 x !cir.double>

  // LLVM-SAME: <1 x double> {{.*}} [[V1:%.*]], <1 x double> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[VMIN_V_I:%.*]] = bitcast <8 x i8> {{.*}} to <1 x double>
  // LLVM:    [[VMIN_V1_I:%.*]] = bitcast <8 x i8> {{.*}} to <1 x double>
  // LLVM:    [[VMIN_V2_I:%.*]] = call <1 x double> @llvm.aarch64.neon.fmin.v1f64(<1 x double> [[VMIN_V_I]], <1 x double> [[VMIN_V1_I]])
  // LLVM:    ret <1 x double> [[VMIN_V2_I]]
  return vmin_f64(v1, v2);
}

// LLVM-LABEL: @test_vminq_f32
// CIR-LABEL: @vminq_f32
float32x4_t test_vminq_f32(float32x4_t v1, float32x4_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmin" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x float> {{.*}} [[V1:%.*]], <4 x float> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[V1]] to <4 x i32>
  // LLVM:    [[TMP1:%.*]] = bitcast <4 x float> [[V2]] to <4 x i32>
  // LLVM:    [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
  // LLVM:    [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
  // LLVM:    [[VMINQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
  // LLVM:    [[VMINQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
  // LLVM:    [[VMINQ_V2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.fmin.v4f32(<4 x float> [[VMINQ_V_I]], <4 x float> [[VMINQ_V1_I]])
  // LLVM:    ret <4 x float> [[VMINQ_V2_I]]
  return vminq_f32(v1, v2);
}

// LLVM-LABEL: @test_vminq_f64
// CIR-LABEL: @vminq_f64
float64x2_t test_vminq_f64(float64x2_t v1, float64x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.fmin" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x double> {{.*}} [[V1:%.*]], <2 x double> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[V1]] to <2 x i64>
  // LLVM:    [[TMP1:%.*]] = bitcast <2 x double> [[V2]] to <2 x i64>
  // LLVM:    [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
  // LLVM:    [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
  // LLVM:    [[VMINQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
  // LLVM:    [[VMINQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
  // LLVM:    [[VMINQ_V2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.fmin.v2f64(<2 x double> [[VMINQ_V_I]], <2 x double> [[VMINQ_V1_I]])
  // LLVM:    ret <2 x double> [[VMINQ_V2_I]]
  return vminq_f64(v1, v2);
}

// LLVM-LABEL: @test_vminnm_f32
// CIR-LABEL: @vminnm_f32
float32x2_t test_vminnm_f32(float32x2_t v1, float32x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnm" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x float> {{.*}} [[V1:%.*]], <2 x float> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[V1]] to <2 x i32>
  // LLVM:    [[TMP1:%.*]] = bitcast <2 x float> [[V2]] to <2 x i32>
  // LLVM:    [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
  // LLVM:    [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
  // LLVM:    [[VMINNM_V_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
  // LLVM:    [[VMINNM_V1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
  // LLVM:    [[VMINNM_V2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fminnm.v2f32(<2 x float> [[VMINNM_V_I]], <2 x float> [[VMINNM_V1_I]])
  // LLVM:    ret <2 x float> [[VMINNM_V2_I]]
  return vminnm_f32(v1, v2);
}

// LLVM-LABEL: @test_vminnm_f64
// CIR-LABEL: @vminnm_f64
float64x1_t test_vminnm_f64(float64x1_t v1, float64x1_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnm" %{{.*}}, %{{.*}} : (!cir.vector<1 x !cir.double>, !cir.vector<1 x !cir.double>) -> !cir.vector<1 x !cir.double>

  // LLVM-SAME: <1 x double> {{.*}} [[V1:%.*]], <1 x double> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[V1]] to i64
  // LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
  // LLVM:    [[TMP1:%.*]] = bitcast <1 x double> [[V2]] to i64
  // LLVM:    [[__P1_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP1]], i64 0
  // LLVM:    [[TMP2:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
  // LLVM:    [[TMP3:%.*]] = bitcast <1 x i64> [[__P1_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
  // LLVM:    [[VMINNM_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <1 x double>
  // LLVM:    [[VMINNM1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <1 x double>
  // LLVM:    [[VMINNM2_I:%.*]] = call <1 x double> @llvm.aarch64.neon.fminnm.v1f64(<1 x double> [[VMINNM_I]], <1 x double> [[VMINNM1_I]])
  // LLVM:    ret <1 x double> [[VMINNM2_I]]
  return vminnm_f64(v1, v2);
}

// LLVM-LABEL: @test_vminnmq_f32
// CIR-LABEL: @vminnmq_f32
float32x4_t test_vminnmq_f32(float32x4_t v1, float32x4_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnm" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x float> {{.*}} [[V1:%.*]], <4 x float> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[V1]] to <4 x i32>
  // LLVM:    [[TMP1:%.*]] = bitcast <4 x float> [[V2]] to <4 x i32>
  // LLVM:    [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
  // LLVM:    [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
  // LLVM:    [[VMINNM_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
  // LLVM:    [[VMINNM_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
  // LLVM:    [[VMINNM_V2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.fminnm.v4f32(<4 x float> [[VMINNM_V_I]], <4 x float> [[VMINNM_V1_I]])
  // LLVM:    ret <4 x float> [[VMINNM_V2_I]]
  return vminnmq_f32(v1, v2);
}

// LLVM-LABEL: @test_vminnmq_f64
// CIR-LABEL: @vminnmq_f64
float64x2_t test_vminnmq_f64(float64x2_t v1, float64x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnm" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x double> {{.*}} [[V1:%.*]], <2 x double> noundef [[V2:%.*]]) {{.*}} {
  // LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[V1]] to <2 x i64>
  // LLVM:    [[TMP1:%.*]] = bitcast <2 x double> [[V2]] to <2 x i64>
  // LLVM:    [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
  // LLVM:    [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
  // LLVM:    [[VMINNM_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
  // LLVM:    [[VMINNM_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
  // LLVM:    [[VMINNM_V2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.fminnm.v2f64(<2 x double> [[VMINNM_V_I]], <2 x double> [[VMINNM_V1_I]])
  // LLVM:    ret <2 x double> [[VMINNM_V2_I]]
  return vminnmq_f64(v1, v2);
}

//===----------------------------------------------------------------------===//
// 2.1.8.6 Pairwise minimum
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#pairwise-minimum
//===----------------------------------------------------------------------===//

// LLVM-LABEL: @test_vpmin_s8(
// CIR-LABEL: @vpmin_s8(
int8x8_t test_vpmin_s8(int8x8_t a, int8x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.sminp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VPMIN_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sminp.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM-NEXT:    ret <8 x i8> [[VPMIN_I]]
  return vpmin_s8(a, b);
}

// LLVM-LABEL: @test_vpmin_s16(
// CIR-LABEL: @vpmin_s16(
int16x4_t test_vpmin_s16(int16x4_t a, int16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.sminp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sminp.v4i16(<4 x i16> [[VPMIN_I]], <4 x i16> [[VPMIN1_I]])
// LLVM-NEXT:    ret <4 x i16> [[VPMIN2_I]]
  return vpmin_s16(a, b);
}

// LLVM-LABEL: @test_vpmin_s32(
// CIR-LABEL: @vpmin_s32(
int32x2_t test_vpmin_s32(int32x2_t a, int32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.sminp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sminp.v2i32(<2 x i32> [[VPMIN_I]], <2 x i32> [[VPMIN1_I]])
// LLVM-NEXT:    ret <2 x i32> [[VPMIN2_I]]
  return vpmin_s32(a, b);
}

// LLVM-LABEL: @test_vpmin_u8(
// CIR-LABEL: @vpmin_u8(
uint8x8_t test_vpmin_u8(uint8x8_t a, uint8x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uminp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VPMIN_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.uminp.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM-NEXT:    ret <8 x i8> [[VPMIN_I]]
  return vpmin_u8(a, b);
}

// LLVM-LABEL: @test_vpmin_u16(
// CIR-LABEL: @vpmin_u16(
uint16x4_t test_vpmin_u16(uint16x4_t a, uint16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uminp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.uminp.v4i16(<4 x i16> [[VPMIN_I]], <4 x i16> [[VPMIN1_I]])
// LLVM-NEXT:    ret <4 x i16> [[VPMIN2_I]]
  return vpmin_u16(a, b);
}

// LLVM-LABEL: @test_vpmin_u32(
// CIR-LABEL: @vpmin_u32(
uint32x2_t test_vpmin_u32(uint32x2_t a, uint32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uminp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.uminp.v2i32(<2 x i32> [[VPMIN_I]], <2 x i32> [[VPMIN1_I]])
// LLVM-NEXT:    ret <2 x i32> [[VPMIN2_I]]
  return vpmin_u32(a, b);
}

// LLVM-LABEL: @test_vpmin_f32(
// CIR-LABEL: @vpmin_f32(
float32x2_t test_vpmin_f32(float32x2_t a, float32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]], <2 x float> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x float> [[B]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fminp.v2f32(<2 x float> [[VPMIN_I]], <2 x float> [[VPMIN1_I]])
// LLVM-NEXT:    ret <2 x float> [[VPMIN2_I]]
  return vpmin_f32(a, b);
}

// LLVM-LABEL: @test_vpminq_s8(
// CIR-LABEL: @vpminq_s8(
int8x16_t test_vpminq_s8(int8x16_t a, int8x16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.sminp" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VPMIN_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.sminp.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
// LLVM-NEXT:    ret <16 x i8> [[VPMIN_I]]
  return vpminq_s8(a, b);
}

// LLVM-LABEL: @test_vpminq_s16(
// CIR-LABEL: @vpminq_s16(
int16x8_t test_vpminq_s16(int16x8_t a, int16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.sminp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sminp.v8i16(<8 x i16> [[VPMIN_I]], <8 x i16> [[VPMIN1_I]])
// LLVM-NEXT:    ret <8 x i16> [[VPMIN2_I]]
  return vpminq_s16(a, b);
}

// LLVM-LABEL: @test_vpminq_s32(
// CIR-LABEL: @vpminq_s32(
int32x4_t test_vpminq_s32(int32x4_t a, int32x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.sminp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sminp.v4i32(<4 x i32> [[VPMIN_I]], <4 x i32> [[VPMIN1_I]])
// LLVM-NEXT:    ret <4 x i32> [[VPMIN2_I]]
  return vpminq_s32(a, b);
}

// LLVM-LABEL: @test_vpminq_u8(
// CIR-LABEL: @vpminq_u8(
uint8x16_t test_vpminq_u8(uint8x16_t a, uint8x16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uminp" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VPMIN_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.uminp.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
// LLVM-NEXT:    ret <16 x i8> [[VPMIN_I]]
  return vpminq_u8(a, b);
}

// LLVM-LABEL: @test_vpminq_u16(
// CIR-LABEL: @vpminq_u16(
uint16x8_t test_vpminq_u16(uint16x8_t a, uint16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uminp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.uminp.v8i16(<8 x i16> [[VPMIN_I]], <8 x i16> [[VPMIN1_I]])
// LLVM-NEXT:    ret <8 x i16> [[VPMIN2_I]]
  return vpminq_u16(a, b);
}

// LLVM-LABEL: @test_vpminq_u32(
// CIR-LABEL: @vpminq_u32(
uint32x4_t test_vpminq_u32(uint32x4_t a, uint32x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uminp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.uminp.v4i32(<4 x i32> [[VPMIN_I]], <4 x i32> [[VPMIN1_I]])
// LLVM-NEXT:    ret <4 x i32> [[VPMIN2_I]]
  return vpminq_u32(a, b);
}

// LLVM-LABEL: @test_vpminq_f32(
// CIR-LABEL: @vpminq_f32(
float32x4_t test_vpminq_f32(float32x4_t a, float32x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]], <4 x float> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x float> [[B]] to <4 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.fminp.v4f32(<4 x float> [[VPMIN_I]], <4 x float> [[VPMIN1_I]])
// LLVM-NEXT:    ret <4 x float> [[VPMIN2_I]]
  return vpminq_f32(a, b);
}

// LLVM-LABEL: @test_vpminq_f64(
// CIR-LABEL: @vpminq_f64(
float64x2_t test_vpminq_f64(float64x2_t a, float64x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]], <2 x double> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x double> [[B]] to <2 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
// LLVM-NEXT:    [[VPMIN_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
// LLVM-NEXT:    [[VPMIN1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
// LLVM-NEXT:    [[VPMIN2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.fminp.v2f64(<2 x double> [[VPMIN_I]], <2 x double> [[VPMIN1_I]])
// LLVM-NEXT:    ret <2 x double> [[VPMIN2_I]]
  return vpminq_f64(a, b);
}

// LLVM-LABEL: @test_vpmins_f32(
// CIR-LABEL: @vpmins_f32(
float32_t test_vpmins_f32(float32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminv" %{{.*}} : (!cir.vector<2 x !cir.float>) -> !cir.float

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VPMINS_F32_I:%.*]] = call float @llvm.aarch64.neon.fminv.f32.v2f32(<2 x float> [[A]])
// LLVM-NEXT:    ret float [[VPMINS_F32_I]]
  return vpmins_f32(a);
}

//===----------------------------------------------------------------------===//
// 2.1.8.7 Pairwise minimum (IEEE754)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#pairwise-minimum-ieee754
//===----------------------------------------------------------------------===//

// LLVM-LABEL: @test_vpminnm_f32(
// CIR-LABEL: @vpminnm_f32(
float32x2_t test_vpminnm_f32(float32x2_t a, float32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnmp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]], <2 x float> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x float> [[B]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
// LLVM-NEXT:    [[VPMINNM_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
// LLVM-NEXT:    [[VPMINNM1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
// LLVM-NEXT:    [[VPMINNM2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fminnmp.v2f32(<2 x float> [[VPMINNM_I]], <2 x float> [[VPMINNM1_I]])
// LLVM-NEXT:    ret <2 x float> [[VPMINNM2_I]]
  return vpminnm_f32(a, b);
}

// LLVM-LABEL: @test_vpminnmq_f32(
// CIR-LABEL: @vpminnmq_f32(
float32x4_t test_vpminnmq_f32(float32x4_t a, float32x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnmp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]], <4 x float> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x float> [[B]] to <4 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
// LLVM-NEXT:    [[VPMINNM_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
// LLVM-NEXT:    [[VPMINNM1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
// LLVM-NEXT:    [[VPMINNM2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.fminnmp.v4f32(<4 x float> [[VPMINNM_I]], <4 x float> [[VPMINNM1_I]])
// LLVM-NEXT:    ret <4 x float> [[VPMINNM2_I]]
  return vpminnmq_f32(a, b);
}

// LLVM-LABEL: @test_vpminnmq_f64(
// CIR-LABEL: @vpminnmq_f64(
float64x2_t test_vpminnmq_f64(float64x2_t a, float64x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnmp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]], <2 x double> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x double> [[B]] to <2 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
// LLVM-NEXT:    [[VPMINNM_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
// LLVM-NEXT:    [[VPMINNM1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
// LLVM-NEXT:    [[VPMINNM2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.fminnmp.v2f64(<2 x double> [[VPMINNM_I]], <2 x double> [[VPMINNM1_I]])
// LLVM-NEXT:    ret <2 x double> [[VPMINNM2_I]]
  return vpminnmq_f64(a, b);
}

// LLVM-LABEL: @test_vpminqd_f64(
// CIR-LABEL: @vpminqd_f64(
float64_t test_vpminqd_f64(float64x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminv" %{{.*}} : (!cir.vector<2 x !cir.double>) -> !cir.double

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[VPMINQD_F64_I:%.*]] = call double @llvm.aarch64.neon.fminv.f64.v2f64(<2 x double> [[A]])
// LLVM-NEXT:    ret double [[VPMINQD_F64_I]]
  return vpminqd_f64(a);
}

// LLVM-LABEL: @test_vpminnms_f32(
// CIR-LABEL: @vpminnms_f32(
float32_t test_vpminnms_f32(float32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnmv" %{{.*}} : (!cir.vector<2 x !cir.float>) -> !cir.float

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VPMINNMS_F32_I:%.*]] = call float @llvm.aarch64.neon.fminnmv.f32.v2f32(<2 x float> [[A]])
// LLVM-NEXT:    ret float [[VPMINNMS_F32_I]]
  return vpminnms_f32(a);
}

// LLVM-LABEL: @test_vpminnmqd_f64(
// CIR-LABEL: @vpminnmqd_f64(
float64_t test_vpminnmqd_f64(float64x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnmv" %{{.*}} : (!cir.vector<2 x !cir.double>) -> !cir.double

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[VPMINNMQD_F64_I:%.*]] = call double @llvm.aarch64.neon.fminnmv.f64.v2f64(<2 x double> [[A]])
// LLVM-NEXT:    ret double [[VPMINNMQD_F64_I]]
  return vpminnmqd_f64(a);
}

//===------------------------------------------------------===//
// 2.1.3.1.1. Vector Shift Left
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-shift-left
//===------------------------------------------------------===//

// ALL-LABEL: test_vshld_n_s64
int64_t test_vshld_n_s64(int64_t a) {
  // CIR: cir.shift(left, {{.*}})

  // LLVM-SAME: i64 {{.*}} [[A:%.*]])
  // LLVM: [[SHL_N:%.*]] = shl i64 [[A]], 1
  // LLVM: ret i64 [[SHL_N]]
  return (int64_t)vshld_n_s64(a, 1);
}

// ALL-LABEL: test_vshld_n_u64
int64_t test_vshld_n_u64(int64_t a) {
  // CIR: cir.shift(left, {{.*}})

  // LLVM-SAME: i64 {{.*}} [[A:%.*]])
  // LLVM: [[SHL_N:%.*]] = shl i64 [[A]], 1
  // LLVM: ret i64 [[SHL_N]]
  return (int64_t)vshld_n_u64(a, 1);
}

// LLVM-LABEL: test_vshld_s64
// CIR-LABEL: vshld_s64
int64_t test_vshld_s64(int64_t a,int64_t b) {
 // CIR:  cir.call_llvm_intrinsic "aarch64.neon.sshl" %{{.*}}, %{{.*}} : (!s64i, !s64i) -> !s64i

 // LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]]) #[[ATTR0:[0-9]+]] {
 // LLVM:    [[VSHLD_S64_I:%.*]] = call i64 @llvm.aarch64.neon.sshl.i64(i64 [[A]], i64 [[B]])
 // LLVM:    ret i64 [[VSHLD_S64_I]]
  return (int64_t)vshld_s64(a, b);
}

// LLVM-LABEL: test_vshld_u64
// CIR-LABEL: vshld_u64
int64_t test_vshld_u64(int64_t a,int64_t b) {
 // CIR:  cir.call_llvm_intrinsic "aarch64.neon.ushl" %{{.*}}, %{{.*}} : (!u64i, !s64i) -> !u64i

 // LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]]) #[[ATTR0:[0-9]+]] {
 // LLVM:    [[VSHLD_S64_I:%.*]] = call i64 @llvm.aarch64.neon.ushl.i64(i64 [[A]], i64 [[B]])
 // LLVM:    ret i64 [[VSHLD_S64_I]]
  return (int64_t)vshld_u64(a, b);
}

// ALL-LABEL: test_vshlq_n_s8
int8x16_t test_vshlq_n_s8(int8x16_t a) {
// CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<16 x !s8i>, %{{.*}} : !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[VSHL_N:%.*]] = shl <16 x i8> [[A]], splat (i8 3)
// LLVM:    ret <16 x i8> [[VSHL_N]]
//
 return vshlq_n_s8(a, 3);
}

// ALL-LABEL: test_vshlq_n_s16
int16x8_t test_vshlq_n_s16(int16x8_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<8 x !s16i>, %{{.*}} : !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM:    [[VSHL_N:%.*]] = shl <8 x i16> [[TMP1]], splat (i16 3)
// LLVM:    ret <8 x i16> [[VSHL_N]]
 return vshlq_n_s16(a, 3);
}

// ALL-LABEL: test_vshlq_n_s32
int32x4_t test_vshlq_n_s32(int32x4_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<4 x !s32i>, %{{.*}} : !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM:    [[VSHL_N:%.*]] = shl <4 x i32> [[TMP1]], splat (i32 3)
// LLVM:    ret <4 x i32> [[VSHL_N]]
 return vshlq_n_s32(a, 3);
}

// ALL-LABEL: test_vshlq_n_s64
int64x2_t test_vshlq_n_s64(int64x2_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<2 x !s64i>, %{{.*}} : !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM:    [[VSHL_N:%.*]] = shl <2 x i64> [[TMP1]], splat (i64 3)
// LLVM:    ret <2 x i64> [[VSHL_N]]
 return vshlq_n_s64(a, 3);
}

// ALL-LABEL: test_vshlq_n_u8
uint8x16_t test_vshlq_n_u8(uint8x16_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<16 x !u8i>, %{{.*}} : !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[VSHL_N:%.*]] = shl <16 x i8> [[A]], splat (i8 3)
// LLVM:    ret <16 x i8> [[VSHL_N]]
 return vshlq_n_u8(a, 3);
}

// ALL-LABEL: test_vshlq_n_u16
uint16x8_t test_vshlq_n_u16(uint16x8_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<8 x !u16i>, %{{.*}} : !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM:    [[VSHL_N:%.*]] = shl <8 x i16> [[TMP1]], splat (i16 3)
// LLVM:    ret <8 x i16> [[VSHL_N]]
 return vshlq_n_u16(a, 3);
}

// ALL-LABEL: test_vshlq_n_u32
uint32x4_t test_vshlq_n_u32(uint32x4_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<4 x !u32i>, %{{.*}} : !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM:    [[VSHL_N:%.*]] = shl <4 x i32> [[TMP1]], splat (i32 3)
// LLVM:    ret <4 x i32> [[VSHL_N]]
 return vshlq_n_u32(a, 3);
}

// ALL-LABEL: test_vshlq_n_u64
uint64x2_t test_vshlq_n_u64(uint64x2_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<2 x !u64i>, %{{.*}} : !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM:    [[VSHL_N:%.*]] = shl <2 x i64> [[TMP1]], splat (i64 3)
// LLVM:    ret <2 x i64> [[VSHL_N]]
 return vshlq_n_u64(a, 3);
}

// ALL-LABEL: test_vshl_n_s8
int8x8_t test_vshl_n_s8(int8x8_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<8 x !s8i>, %{{.*}} : !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[VSHL_N:%.*]] = shl <8 x i8> [[A]], splat (i8 3)
// LLVM:    ret <8 x i8> [[VSHL_N]]
 return vshl_n_s8(a, 3);
}

// ALL-LABEL: test_vshl_n_s16
int16x4_t test_vshl_n_s16(int16x4_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<4 x !s16i>, %{{.*}} : !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM:    [[VSHL_N:%.*]] = shl <4 x i16> [[TMP1]], splat (i16 3)
// LLVM:    ret <4 x i16> [[VSHL_N]]
 return vshl_n_s16(a, 3);
}

// ALL-LABEL: test_vshl_n_s32
int32x2_t test_vshl_n_s32(int32x2_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<2 x !s32i>, %{{.*}} : !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM:    [[VSHL_N:%.*]] = shl <2 x i32> [[TMP1]], splat (i32 3)
// LLVM:    ret <2 x i32> [[VSHL_N]]
 return vshl_n_s32(a, 3);
}

// ALL-LABEL: test_vshl_n_s64
int64x1_t test_vshl_n_s64(int64x1_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<1 x !s64i>, %{{.*}} : !cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM:    [[VSHL_N:%.*]] = shl <1 x i64> [[TMP1]], splat (i64 1)
// LLVM:    ret <1 x i64> [[VSHL_N]]
 return vshl_n_s64(a, 1);
}

// ALL-LABEL: test_vshl_n_u8
uint8x8_t test_vshl_n_u8(uint8x8_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<8 x !u8i>, %{{.*}} : !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[VSHL_N:%.*]] = shl <8 x i8> [[A]], splat (i8 3)
// LLVM:    ret <8 x i8> [[VSHL_N]]
 return vshl_n_u8(a, 3);
}

// ALL-LABEL: test_vshl_n_u16
uint16x4_t test_vshl_n_u16(uint16x4_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<4 x !u16i>, %{{.*}} : !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM:    [[VSHL_N:%.*]] = shl <4 x i16> [[TMP1]], splat (i16 3)
// LLVM:    ret <4 x i16> [[VSHL_N]]
 return vshl_n_u16(a, 3);
}

// ALL-LABEL: test_vshl_n_u32
uint32x2_t test_vshl_n_u32(uint32x2_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<2 x !u32i>, %{{.*}} : !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM:    [[VSHL_N:%.*]] = shl <2 x i32> [[TMP1]], splat (i32 3)
// LLVM:    ret <2 x i32> [[VSHL_N]]
 return vshl_n_u32(a, 3);
}

// ALL-LABEL: test_vshl_n_u64
uint64x1_t test_vshl_n_u64(uint64x1_t a) {
 // CIR: [[RES:%.*]] = cir.shift(left, %{{.*}} : !cir.vector<1 x !u64i>, %{{.*}} : !cir.vector<1 x !u64i>) -> !cir.vector<1 x !u64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM:    [[VSHL_N:%.*]] = shl <1 x i64> [[TMP1]], splat (i64 1)
// LLVM:    ret <1 x i64> [[VSHL_N]]
 return vshl_n_u64(a, 1);
}

// LLVM-LABEL: test_vshl_s8
// CIR-LABEL: vshl_s8
int8x8_t test_vshl_s8(int8x8_t a, int8x8_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.sshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[VSHL_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sshl.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM:    ret <8 x i8> [[VSHL_V_I]]
  return vshl_s8(a, b);
}

// LLVM-LABEL: test_vshl_s16
// CIR-LABEL: vshl_s16
int16x4_t test_vshl_s16(int16x4_t a, int16x4_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.sshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM:    [[VSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM:    [[VSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM:    [[VSHL_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sshl.v4i16(<4 x i16> [[VSHL_V_I]], <4 x i16> [[VSHL_V1_I]])
// LLVM:    [[VSHL_V3_I:%.*]] = bitcast <4 x i16> [[VSHL_V2_I]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[VSHL_V3_I]] to <4 x i16>
// LLVM:    ret <4 x i16> [[TMP2]]
  return vshl_s16(a, b);
}

// LLVM-LABEL: test_vshl_s32
// CIR-LABEL: vshl_s32
int32x2_t test_vshl_s32(int32x2_t a, int32x2_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.sshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM:    [[VSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM:    [[VSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM:    [[VSHL_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sshl.v2i32(<2 x i32> [[VSHL_V_I]], <2 x i32> [[VSHL_V1_I]])
// LLVM:    [[VSHL_V3_I:%.*]] = bitcast <2 x i32> [[VSHL_V2_I]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[VSHL_V3_I]] to <2 x i32>
// LLVM:    ret <2 x i32> [[TMP2]]
  return vshl_s32(a, b);
}

// LLVM-LABEL: test_vshl_s64
// CIR-LABEL: vshl_s64
int64x1_t test_vshl_s64(int64x1_t a, int64x1_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.sshl" %{{.*}}, %{{.*}} : (!cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM:    [[VSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM:    [[VSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM:    [[VSHL_V2_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.sshl.v1i64(<1 x i64> [[VSHL_V_I]], <1 x i64> [[VSHL_V1_I]])
// LLVM:    [[VSHL_V3_I:%.*]] = bitcast <1 x i64> [[VSHL_V2_I]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[VSHL_V3_I]] to i64
// LLVM:    [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP2]], i64 0
// LLVM-NEXT:    ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vshl_s64(a, b);
}

// LLVM-LABEL: test_vshl_u8
// CIR-LABEL: vshl_u8
uint8x8_t test_vshl_u8(uint8x8_t a, int8x8_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.ushl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]]) #[[ATTR0]] {
// LLVM:    [[VSHL_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.ushl.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM:    ret <8 x i8> [[VSHL_V_I]]
  return vshl_u8(a, b);
}

// LLVM-LABEL: test_vshl_u16
// CIR-LABEL: vshl_u16
uint16x4_t test_vshl_u16(uint16x4_t a, int16x4_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.ushl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM:    [[VSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM:    [[VSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM:    [[VSHL_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.ushl.v4i16(<4 x i16> [[VSHL_V_I]], <4 x i16> [[VSHL_V1_I]])
// LLVM:    [[VSHL_V3_I:%.*]] = bitcast <4 x i16> [[VSHL_V2_I]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[VSHL_V3_I]] to <4 x i16>
// LLVM:    ret <4 x i16> [[TMP2]]
  return vshl_u16(a, b);
}

// LLVM-LABEL: test_vshl_u32
// CIR-LABEL: vshl_u32
uint32x2_t test_vshl_u32(uint32x2_t a, int32x2_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.ushl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM:    [[VSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM:    [[VSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM:    [[VSHL_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.ushl.v2i32(<2 x i32> [[VSHL_V_I]], <2 x i32> [[VSHL_V1_I]])
// LLVM:    [[VSHL_V3_I:%.*]] = bitcast <2 x i32> [[VSHL_V2_I]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[VSHL_V3_I]] to <2 x i32>
// LLVM:    ret <2 x i32> [[TMP2]]
  return vshl_u32(a, b);
}

// LLVM-LABEL: test_vshl_u64
// CIR-LABEL: vshl_u64
uint64x1_t test_vshl_u64(uint64x1_t a, int64x1_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.ushl" %{{.*}}, %{{.*}} : (!cir.vector<1 x !u64i>, !cir.vector<1 x !u64i>) -> !cir.vector<1 x !u64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM:    [[VSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM:    [[VSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM:    [[VSHL_V2_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.ushl.v1i64(<1 x i64> [[VSHL_V_I]], <1 x i64> [[VSHL_V1_I]])
// LLVM:    [[VSHL_V3_I:%.*]] = bitcast <1 x i64> [[VSHL_V2_I]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[VSHL_V3_I]] to i64
// LLVM:    [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP2]], i64 0
// LLVM:    ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vshl_u64(a, b);
}

// LLVM-LABEL: test_vshlq_s8
// CIR-LABEL: vshlq_s8
int8x16_t test_vshlq_s8(int8x16_t a, int8x16_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.sshl" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

// LLVM: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[VSHLQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.sshl.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
// LLVM:    ret <16 x i8> [[VSHLQ_V_I]]
  return vshlq_s8(a, b);
}

// LLVM-LABEL: test_vshlq_s16
// CIR-LABEL: vshlq_s16
int16x8_t test_vshlq_s16(int16x8_t a, int16x8_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.sshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>


// LLVM: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM:    [[VSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM:    [[VSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM:    [[VSHLQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sshl.v8i16(<8 x i16> [[VSHLQ_V_I]], <8 x i16> [[VSHLQ_V1_I]])
// LLVM:    [[VSHLQ_V3_I:%.*]] = bitcast <8 x i16> [[VSHLQ_V2_I]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[VSHLQ_V3_I]] to <8 x i16>
// LLVM:    ret <8 x i16> [[TMP2]]
//
  return vshlq_s16(a, b);
}

// LLVM-LABEL: test_vshlq_s32
// CIR-LABEL: vshlq_s32
int32x4_t test_vshlq_s32(int32x4_t a, int32x4_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.sshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

// LLVM: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM:    [[VSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM:    [[VSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM:    [[VSHLQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sshl.v4i32(<4 x i32> [[VSHLQ_V_I]], <4 x i32> [[VSHLQ_V1_I]])
// LLVM:    [[VSHLQ_V3_I:%.*]] = bitcast <4 x i32> [[VSHLQ_V2_I]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[VSHLQ_V3_I]] to <4 x i32>
// LLVM:    ret <4 x i32> [[TMP2]]
  return vshlq_s32(a, b);
}

// LLVM-LABEL: test_vshlq_s64
// CIR-LABEL: vshlq_s64
int64x2_t test_vshlq_s64(int64x2_t a, int64x2_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.sshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

// LLVM: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM:    [[VSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM:    [[VSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM:    [[VSHLQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.sshl.v2i64(<2 x i64> [[VSHLQ_V_I]], <2 x i64> [[VSHLQ_V1_I]])
// LLVM:    [[VSHLQ_V3_I:%.*]] = bitcast <2 x i64> [[VSHLQ_V2_I]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[VSHLQ_V3_I]] to <2 x i64>
// LLVM:    ret <2 x i64> [[TMP2]]
  return vshlq_s64(a, b);
}

// LLVM-LABEL: test_vshlq_u8
// CIR-LABEL: vshlq_u8
uint8x16_t test_vshlq_u8(uint8x16_t a, int8x16_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.ushl" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

// LLVM: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[VSHLQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.ushl.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
// LLVM:    ret <16 x i8> [[VSHLQ_V_I]]
  return vshlq_u8(a, b);
}

// LLVM-LABEL: test_vshlq_u16
// CIR-LABEL: vshlq_u16
uint16x8_t test_vshlq_u16(uint16x8_t a, int16x8_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.ushl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>


// LLVM: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM:    [[VSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM:    [[VSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM:    [[VSHLQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.ushl.v8i16(<8 x i16> [[VSHLQ_V_I]], <8 x i16> [[VSHLQ_V1_I]])
// LLVM:    [[VSHLQ_V3_I:%.*]] = bitcast <8 x i16> [[VSHLQ_V2_I]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[VSHLQ_V3_I]] to <8 x i16>
// LLVM:    ret <8 x i16> [[TMP2]]
//
  return vshlq_u16(a, b);
}


// LLVM-LABEL: test_vshlq_u32
// CIR-LABEL: vshlq_u32
uint32x4_t test_vshlq_u32(uint32x4_t a, int32x4_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.ushl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM:    [[VSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM:    [[VSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM:    [[VSHLQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.ushl.v4i32(<4 x i32> [[VSHLQ_V_I]], <4 x i32> [[VSHLQ_V1_I]])
// LLVM:    [[VSHLQ_V3_I:%.*]] = bitcast <4 x i32> [[VSHLQ_V2_I]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[VSHLQ_V3_I]] to <4 x i32>
// LLVM:    ret <4 x i32> [[TMP2]]
  return vshlq_u32(a, b);
}

// LLVM-LABEL: test_vshlq_u64
// CIR-LABEL: vshlq_u64
uint64x2_t test_vshlq_u64(uint64x2_t a, int64x2_t b) {
// CIR: [[RES:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.ushl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u64i>, !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

// LLVM: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]]) #{{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM:    [[VSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM:    [[VSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM:    [[VSHLQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.ushl.v2i64(<2 x i64> [[VSHLQ_V_I]], <2 x i64> [[VSHLQ_V1_I]])
// LLVM:    [[VSHLQ_V3_I:%.*]] = bitcast <2 x i64> [[VSHLQ_V2_I]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[VSHLQ_V3_I]] to <2 x i64>
// LLVM:    ret <2 x i64> [[TMP2]]
  return vshlq_u64(a, b);
}

//===------------------------------------------------------===//
// 2.1.3.2.1 Vector shift right
//===------------------------------------------------------===//

// ALL-LABEL: @test_vshr_n_s8(
int8x8_t test_vshr_n_s8(int8x8_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !s8i, !cir.vector<8 x !s8i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<8 x !s8i>, {{%.*}} : !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:   [[VSHR_N:%.*]] = ashr <8 x i8> {{.*}}, splat (i8 3)
// LLVM:   ret <8 x i8> [[VSHR_N]]
  return vshr_n_s8(a, 3);
}

// LLVM-LABEL: @test_vshr_n_s16(
// CIR-LABEL: @test_vshr_n_s16(
int16x4_t test_vshr_n_s16(int16x4_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !s16i, !cir.vector<4 x !s16i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<4 x !s16i>, {{%.*}} : !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:   [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM:   [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM:   [[VSHR_N:%.*]] = ashr <4 x i16> [[TMP1]], splat (i16 3)
// LLVM:   ret <4 x i16> [[VSHR_N]]
  return vshr_n_s16(a, 3);
}

// ALL-LABEL: @test_vshr_n_s32(
int32x2_t test_vshr_n_s32(int32x2_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !s32i, !cir.vector<2 x !s32i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<2 x !s32i>, {{%.*}} : !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:  [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM:  [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM:  [[VSHR_N:%.*]] = ashr <2 x i32> [[TMP1]], splat (i32 3)
// LLVM:  ret <2 x i32> [[VSHR_N]]
  return vshr_n_s32(a, 3);
}

// ALL-LABEL: @test_vshr_n_s64(
int64x1_t test_vshr_n_s64(int64x1_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !s64i, !cir.vector<1 x !s64i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<1 x !s64i>, {{%.*}} : !cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VSHR_N:%.*]] = ashr <1 x i64> [[TMP1]], splat (i64 1)
// LLVM: ret <1 x i64> [[VSHR_N]]
  return vshr_n_s64(a, 1);
}

// ALL-LABEL: @test_vshrq_n_s8(
int8x16_t test_vshrq_n_s8(int8x16_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !s8i, !cir.vector<16 x !s8i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<16 x !s8i>, {{%.*}} : !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[VSHR_N:%.*]] = ashr <16 x i8> {{.*}}, splat (i8 3)
// LLVM: ret <16 x i8> [[VSHR_N]]
  return vshrq_n_s8(a, 3);
}

// ALL-LABEL: @test_vshrq_n_s16(
int16x8_t test_vshrq_n_s16(int16x8_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !s16i, !cir.vector<8 x !s16i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<8 x !s16i>, {{%.*}} : !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VSHR_N:%.*]] = ashr <8 x i16> [[TMP1]], splat (i16 3)
// LLVM: ret <8 x i16> [[VSHR_N]]
  return vshrq_n_s16(a, 3);
}

// ALL-LABEL: @test_vshrq_n_s32(
int32x4_t test_vshrq_n_s32(int32x4_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !s32i, !cir.vector<4 x !s32i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<4 x !s32i>, {{%.*}} : !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM: [[VSHR_N:%.*]] = ashr <4 x i32> [[TMP1]], splat (i32 3)
// LLVM: ret <4 x i32> [[VSHR_N]]
  return vshrq_n_s32(a, 3);
}

// ALL-LABEL: @test_vshrq_n_s64(
int64x2_t test_vshrq_n_s64(int64x2_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !s64i, !cir.vector<2 x !s64i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<2 x !s64i>, {{%.*}} : !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VSHR_N:%.*]] = ashr <2 x i64> [[TMP1]], splat (i64 3)
// LLVM: ret <2 x i64> [[VSHR_N]]
  return vshrq_n_s64(a, 3);
}

// ALL-LABEL: @test_vshr_n_u8(
uint8x8_t test_vshr_n_u8(uint8x8_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !u8i, !cir.vector<8 x !u8i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<8 x !u8i>, {{%.*}} : !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[VSHR_N:%.*]] = lshr <8 x i8> {{.*}}, splat (i8 3)
// LLVM: ret <8 x i8> [[VSHR_N]]
  return vshr_n_u8(a, 3);
}

// ALL-LABEL: @test_vshr_n_u16(
uint16x4_t test_vshr_n_u16(uint16x4_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !u16i, !cir.vector<4 x !u16i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<4 x !u16i>, {{%.*}} : !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM: [[VSHR_N:%.*]] = lshr <4 x i16> [[TMP1]], splat (i16 3)
// LLVM: ret <4 x i16> [[VSHR_N]]
  return vshr_n_u16(a, 3);
}

// ALL-LABEL: @test_vshr_n_u32(
uint32x2_t test_vshr_n_u32(uint32x2_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !u32i, !cir.vector<2 x !u32i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<2 x !u32i>, {{%.*}} : !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM: [[VSHR_N:%.*]] = lshr <2 x i32> [[TMP1]], splat (i32 3)
// LLVM: ret <2 x i32> [[VSHR_N]]
  return vshr_n_u32(a, 3);
}

// ALL-LABEL: @test_vshr_n_u64(
uint64x1_t test_vshr_n_u64(uint64x1_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !u64i, !cir.vector<1 x !u64i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<1 x !u64i>, {{%.*}} : !cir.vector<1 x !u64i>) -> !cir.vector<1 x !u64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VSHR_N:%.*]] = lshr <1 x i64> [[TMP1]], splat (i64 3)
// ret <1 x i64> [[VSHR_N]]
  return vshr_n_u64(a, 3);
}

// ALL-LABEL: @test_vshrq_n_u8(
uint8x16_t test_vshrq_n_u8(uint8x16_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !u8i, !cir.vector<16 x !u8i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<16 x !u8i>, {{%.*}} : !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[VSHR_N:%.*]] = lshr <16 x i8> {{.*}}, splat (i8 3)
// LLVM: ret <16 x i8> [[VSHR_N]]
  return vshrq_n_u8(a, 3);
}

// ALL-LABEL: @test_vshrq_n_u16(
uint16x8_t test_vshrq_n_u16(uint16x8_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !u16i, !cir.vector<8 x !u16i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<8 x !u16i>, {{%.*}} : !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VSHR_N:%.*]] = lshr <8 x i16> [[TMP1]], splat (i16 3)
// LLVM: ret <8 x i16> [[VSHR_N]]
  return vshrq_n_u16(a, 3);
}

// ALL-LABEL: @test_vshrq_n_u32(
uint32x4_t test_vshrq_n_u32(uint32x4_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !u32i, !cir.vector<4 x !u32i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<4 x !u32i>, {{%.*}} : !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM: [[VSHR_N:%.*]] = lshr <4 x i32> [[TMP1]], splat (i32 3)
// LLVM: ret <4 x i32> [[VSHR_N]]
  return vshrq_n_u32(a, 3);
}

// ALL-LABEL: @test_vshrq_n_u64(
uint64x2_t test_vshrq_n_u64(uint64x2_t a) {
// CIR: {{%.*}} = cir.vec.splat {{%.*}} : !u64i, !cir.vector<2 x !u64i>
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !cir.vector<2 x !u64i>, {{%.*}} : !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VSHR_N:%.*]] = lshr <2 x i64> [[TMP1]], splat (i64 3)
// LLVM: ret <2 x i64> [[VSHR_N]]
  return vshrq_n_u64(a, 3);
}

// ALL-LABEL: @test_vshrd_n_s64(
int64_t test_vshrd_n_s64(int64_t a) {
// CIR: {{%.*}} = cir.shift(right, {{%.*}} : !s64i, {{%.*}} : !s64i) -> !s64i

// LLVM-SAME: i64 {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:   [[SHRD_N:%.*]] = ashr i64 {{.*}}, 1
// LLVM:   ret i64 [[SHRD_N]]
  return (int64_t)vshrd_n_s64(a, 1);
}

// ALL-LABEL: @test_vshrd_n_u64(
uint64_t test_vshrd_n_u64(uint64_t a) {
// CIR: {{.*}} = cir.const #cir.int<0> : !u64i
// CIR: cir.return {{.*}} : !u64i

// LLVM-SAME: i64 {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:   ret i64 0
  return (uint64_t)vshrd_n_u64(a, 64);
}

// ALL-LABEL: @test_vshrd_n_u64_2(
uint64_t test_vshrd_n_u64_2() {
// CIR: {{.*}} = cir.const #cir.int<0> : !u64i
// CIR: cir.return {{.*}} : !u64i

// LLVM-SAME: {{.*}} {
// LLVM: ret i64 0
  uint64_t a = UINT64_C(0xf000000000000000);
  return vshrd_n_u64(a, 64);
}

//===------------------------------------------------------===//
// 2.1.8.5 Bitwise select
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#markdown-toc-bitwise-select
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vbsl_s8(
// CIR-LABEL: @vbsl_s8(
int8x8_t test_vbsl_s8(uint8x8_t v1, int8x8_t v2, int8x8_t v3) {
  // CIR: [[MASK_PTR:%.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u8i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[AND:%.*]] = cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: [[NOT:%.*]] = cir.not %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> {{.*}} [[V2:%.*]], <8 x i8> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[VBSL_I:%.*]] = and <8 x i8> [[V1]], [[V2]]
  // LLVM: [[TMP0:%.*]] = xor <8 x i8> [[V1]], splat (i8 -1)
  // LLVM: [[VBSL1_I:%.*]] = and <8 x i8> [[TMP0]], [[V3]]
  // LLVM: [[VBSL2_I:%.*]] = or <8 x i8> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: ret <8 x i8> [[VBSL2_I]]
  return vbsl_s8(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_s8(
// CIR-LABEL: @vbslq_s8(
int8x16_t test_vbslq_s8(uint8x16_t v1, int8x16_t v2, int8x16_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !u8i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[AND:%.*]] = cir.and %{{.*}}, %{{.*}} : !cir.vector<16 x !s8i>
  // CIR: [[NOT:%.*]] = cir.not %{{.*}} : !cir.vector<16 x !s8i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], %{{.*}} : !cir.vector<16 x !s8i>
  // CIR: cir.or [[AND]], [[AND2]] : !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> {{.*}} [[V2:%.*]], <16 x i8> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[VBSL_I:%.*]] = and <16 x i8> [[V1]], [[V2]]
  // LLVM: [[TMP0:%.*]] = xor <16 x i8> [[V1]], splat (i8 -1)
  // LLVM: [[VBSL1_I:%.*]] = and <16 x i8> [[TMP0]], [[V3]]
  // LLVM: [[VBSL2_I:%.*]] = or <16 x i8> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: ret <16 x i8> [[VBSL2_I]]
  return vbslq_s8(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_s16(
// CIR-LABEL: @vbsl_s16(
int8x8_t test_vbsl_s16(uint16x4_t v1, int16x4_t v2, int16x4_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u16i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !s16i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !s16i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<4 x !s16i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<4 x !s16i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<4 x !s16i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> {{.*}} [[V2:%.*]], <4 x i16> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x i16> [[V1]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <4 x i16> [[V3]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <4 x i16>
  // LLVM: [[VBSL3_I:%.*]] = and <4 x i16> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <4 x i16> [[VBSL_I]], splat (i16 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <4 x i16> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <4 x i16> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: [[TMP4:%.*]] = bitcast <4 x i16> [[VBSL5_I]] to <8 x i8>
  // LLVM: ret <8 x i8> [[TMP4]]
  return (int8x8_t)vbsl_s16(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_s16(
// CIR-LABEL: @vbslq_s16(
int16x8_t test_vbslq_s16(uint16x8_t v1, int16x8_t v2, int16x8_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !s16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !s16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<8 x !s16i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<8 x !s16i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<8 x !s16i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> {{.*}} [[V2:%.*]], <8 x i16> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <8 x i16> [[V1]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i16> [[V3]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <8 x i16>
  // LLVM: [[VBSL3_I:%.*]] = and <8 x i16> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <8 x i16> [[VBSL_I]], splat (i16 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <8 x i16> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <8 x i16> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <8 x i16> [[VBSL5_I]]
  return vbslq_s16(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_s32(
// CIR-LABEL: @vbsl_s32(
int32x2_t test_vbsl_s32(uint32x2_t v1, int32x2_t v2, int32x2_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u32i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !s32i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !s32i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<2 x !s32i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<2 x !s32i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<2 x !s32i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> {{.*}} [[V2:%.*]], <2 x i32> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x i32> [[V1]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i32> [[V3]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x i32>
  // LLVM: [[VBSL3_I:%.*]] = and <2 x i32> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <2 x i32> [[VBSL_I]], splat (i32 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <2 x i32> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <2 x i32> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <2 x i32> [[VBSL5_I]]
  return vbsl_s32(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_s32(
// CIR-LABEL: @vbslq_s32(
int32x4_t test_vbslq_s32(uint32x4_t v1, int32x4_t v2, int32x4_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u32i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !s32i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !s32i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<4 x !s32i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<4 x !s32i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<4 x !s32i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> {{.*}} [[V2:%.*]], <4 x i32> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x i32> [[V1]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <4 x i32> [[V3]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x i32>
  // LLVM: [[VBSL3_I:%.*]] = and <4 x i32> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <4 x i32> [[VBSL_I]], splat (i32 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <4 x i32> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <4 x i32> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <4 x i32> [[VBSL5_I]]
  return vbslq_s32(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_s64(
// CIR-LABEL: @vbsl_s64(
int64x1_t test_vbsl_s64(uint64x1_t v1, int64x1_t v2, int64x1_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !u64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !s64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !s64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<1 x !s64i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<1 x !s64i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<1 x !s64i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<1 x !s64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[V1:%.*]], <1 x i64> {{.*}} [[V2:%.*]], <1 x i64> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <1 x i64> [[V1]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[V2]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <1 x i64> [[V3]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <1 x i64>
  // LLVM: [[VBSL3_I:%.*]] = and <1 x i64> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <1 x i64> [[VBSL_I]], splat (i64 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <1 x i64> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <1 x i64> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <1 x i64> [[VBSL5_I]]
  return vbsl_s64(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_s64(
// CIR-LABEL: @vbslq_s64(
int64x2_t test_vbslq_s64(uint64x2_t v1, int64x2_t v2, int64x2_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !s64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !s64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<2 x !s64i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<2 x !s64i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<2 x !s64i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[V1:%.*]], <2 x i64> {{.*}} [[V2:%.*]], <2 x i64> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x i64> [[V1]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[V2]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i64> [[V3]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x i64>
  // LLVM: [[VBSL3_I:%.*]] = and <2 x i64> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <2 x i64> [[VBSL_I]], splat (i64 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <2 x i64> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <2 x i64> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <2 x i64> [[VBSL5_I]]
  return vbslq_s64(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_u8(
// CIR-LABEL: @vbsl_u8(
uint8x8_t test_vbsl_u8(uint8x8_t v1, uint8x8_t v2, uint8x8_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u8i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u8i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u8i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<8 x !u8i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<8 x !u8i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<8 x !u8i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<8 x !u8i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<8 x !u8i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<8 x !u8i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> {{.*}} [[V2:%.*]], <8 x i8> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[VBSL_I:%.*]] = and <8 x i8> [[V1]], [[V2]]
  // LLVM: [[TMP0:%.*]] = xor <8 x i8> [[V1]], splat (i8 -1)
  // LLVM: [[VBSL1_I:%.*]] = and <8 x i8> [[TMP0]], [[V3]]
  // LLVM: [[VBSL2_I:%.*]] = or <8 x i8> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: ret <8 x i8> [[VBSL2_I]]
  return vbsl_u8(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_u8(
// CIR-LABEL: @vbslq_u8(
uint8x16_t test_vbslq_u8(uint8x16_t v1, uint8x16_t v2, uint8x16_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !u8i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !u8i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !u8i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<16 x !u8i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<16 x !u8i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<16 x !u8i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<16 x !u8i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<16 x !u8i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<16 x !u8i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> {{.*}} [[V2:%.*]], <16 x i8> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[VBSL_I:%.*]] = and <16 x i8> [[V1]], [[V2]]
  // LLVM: [[TMP0:%.*]] = xor <16 x i8> [[V1]], splat (i8 -1)
  // LLVM: [[VBSL1_I:%.*]] = and <16 x i8> [[TMP0]], [[V3]]
  // LLVM: [[VBSL2_I:%.*]] = or <16 x i8> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: ret <16 x i8> [[VBSL2_I]]
  return vbslq_u8(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_u16(
// CIR-LABEL: @vbsl_u16(
uint16x4_t test_vbsl_u16(uint16x4_t v1, uint16x4_t v2, uint16x4_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u16i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u16i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u16i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !u16i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !u16i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !u16i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<4 x !u16i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<4 x !u16i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<4 x !u16i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> {{.*}} [[V2:%.*]], <4 x i16> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x i16> [[V1]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <4 x i16> [[V3]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <4 x i16>
  // LLVM: [[VBSL3_I:%.*]] = and <4 x i16> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <4 x i16> [[VBSL_I]], splat (i16 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <4 x i16> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <4 x i16> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <4 x i16> [[VBSL5_I]]
  return vbsl_u16(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_u16(
// CIR-LABEL: @vbslq_u16(
uint16x8_t test_vbslq_u16(uint16x8_t v1, uint16x8_t v2, uint16x8_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<8 x !u16i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<8 x !u16i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<8 x !u16i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<8 x !u16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> {{.*}} [[V2:%.*]], <8 x i16> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <8 x i16> [[V1]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i16> [[V3]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <8 x i16>
  // LLVM: [[VBSL3_I:%.*]] = and <8 x i16> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <8 x i16> [[VBSL_I]], splat (i16 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <8 x i16> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <8 x i16> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <8 x i16> [[VBSL5_I]]
  return vbslq_u16(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_u32(
// CIR-LABEL: @vbsl_u32(
uint32x2_t test_vbsl_u32(uint32x2_t v1, uint32x2_t v2, uint32x2_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u32i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u32i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u32i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !u32i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !u32i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !u32i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<2 x !u32i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<2 x !u32i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<2 x !u32i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x i32> {{.*}} [[V2:%.*]], <2 x i32> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x i32> [[V1]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V2]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i32> [[V3]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x i32>
  // LLVM: [[VBSL3_I:%.*]] = and <2 x i32> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <2 x i32> [[VBSL_I]], splat (i32 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <2 x i32> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <2 x i32> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <2 x i32> [[VBSL5_I]]
  return vbsl_u32(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_u32(
// CIR-LABEL: @vbslq_u32(
uint32x4_t test_vbslq_u32(uint32x4_t v1, uint32x4_t v2, uint32x4_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u32i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u32i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u32i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<4 x !u32i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<4 x !u32i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<4 x !u32i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x i32> {{.*}} [[V2:%.*]], <4 x i32> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x i32> [[V1]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V2]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <4 x i32> [[V3]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x i32>
  // LLVM: [[VBSL3_I:%.*]] = and <4 x i32> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <4 x i32> [[VBSL_I]], splat (i32 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <4 x i32> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <4 x i32> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <4 x i32> [[VBSL5_I]]
  return vbslq_u32(v1, v2, v3);
}


// LLVM-LABEL: @test_vbsl_u64(
// CIR-LABEL: @vbsl_u64(
uint64x1_t test_vbsl_u64(uint64x1_t v1, uint64x1_t v2, uint64x1_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !u64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !u64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !u64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !u64i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !u64i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !u64i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<1 x !u64i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<1 x !u64i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<1 x !u64i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<1 x !u64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[V1:%.*]], <1 x i64> {{.*}} [[V2:%.*]], <1 x i64> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <1 x i64> [[V1]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[V2]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <1 x i64> [[V3]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <1 x i64>
  // LLVM: [[VBSL3_I:%.*]] = and <1 x i64> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <1 x i64> [[VBSL_I]], splat (i64 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <1 x i64> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <1 x i64> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <1 x i64> [[VBSL5_I]]
  return vbsl_u64(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_u64(
// CIR-LABEL: @vbslq_u64(
uint64x2_t test_vbslq_u64(uint64x2_t v1, uint64x2_t v2, uint64x2_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !u64i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !u64i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !u64i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<2 x !u64i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<2 x !u64i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<2 x !u64i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<2 x !u64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[V1:%.*]], <2 x i64> {{.*}} [[V2:%.*]], <2 x i64> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x i64> [[V1]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[V2]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i64> [[V3]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x i64>
  // LLVM: [[VBSL3_I:%.*]] = and <2 x i64> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <2 x i64> [[VBSL_I]], splat (i64 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <2 x i64> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <2 x i64> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <2 x i64> [[VBSL5_I]]
  return vbslq_u64(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_f32(
// CIR-LABEL: @vbsl_f32(
float32x2_t test_vbsl_f32(uint32x2_t v1, float32x2_t v2, float32x2_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u32i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !cir.float>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !cir.float>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<2 x !s32i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<2 x !s32i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<2 x !s32i>
  // CIR: [[OR:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<2 x !s32i>
  // CIR: cir.cast bitcast [[OR]] : !cir.vector<2 x !s32i> -> !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x i32> {{.*}} [[V1:%.*]], <2 x float> {{.*}} [[V2:%.*]], <2 x float> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x float> [[V2]] to <2 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x float> [[V3]] to <2 x i32>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i32> [[V1]] to <8 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x i32>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x i32>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP4]] to <2 x i32>
  // LLVM: [[VBSL3_I:%.*]] = and <2 x i32> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP5:%.*]] = xor <2 x i32> [[VBSL_I]], splat (i32 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <2 x i32> [[TMP5]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <2 x i32> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: [[TMP6:%.*]] = bitcast <2 x i32> [[VBSL5_I]] to <2 x float>
  // LLVM: ret <2 x float> [[TMP6]]
  return vbsl_f32(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_f32(
// CIR-LABEL: @vbslq_f32(
float32x4_t test_vbslq_f32(uint32x4_t v1, float32x4_t v2, float32x4_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u32i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !cir.float>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !cir.float>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<4 x !s32i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<4 x !s32i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<4 x !s32i>
  // CIR: [[OR:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<4 x !s32i>
  // CIR: cir.cast bitcast [[OR]] : !cir.vector<4 x !s32i> -> !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x i32> {{.*}} [[V1:%.*]], <4 x float> {{.*}} [[V2:%.*]], <4 x float> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x float> [[V2]] to <4 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x float> [[V3]] to <4 x i32>
  // LLVM: [[TMP2:%.*]] = bitcast <4 x i32> [[V1]] to <16 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x i32>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x i32>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP4]] to <4 x i32>
  // LLVM: [[VBSL3_I:%.*]] = and <4 x i32> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP5:%.*]] = xor <4 x i32> [[VBSL_I]], splat (i32 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <4 x i32> [[TMP5]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <4 x i32> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: [[TMP6:%.*]] = bitcast <4 x i32> [[VBSL5_I]] to <4 x float>
  // LLVM: ret <4 x float> [[TMP6]]
  return vbslq_f32(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_p8(
// CIR-LABEL: @vbsl_p8(
poly8x8_t test_vbsl_p8(uint8x8_t v1, poly8x8_t v2, poly8x8_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u8i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u8i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u8i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[AND:%.*]] = cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: [[NOT:%.*]] = cir.not %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> {{.*}} [[V2:%.*]], <8 x i8> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[VBSL_I:%.*]] = and <8 x i8> [[V1]], [[V2]]
  // LLVM: [[TMP0:%.*]] = xor <8 x i8> [[V1]], splat (i8 -1)
  // LLVM: [[VBSL1_I:%.*]] = and <8 x i8> [[TMP0]], [[V3]]
  // LLVM: [[VBSL2_I:%.*]] = or <8 x i8> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: ret <8 x i8> [[VBSL2_I]]
  return vbsl_p8(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_p8(
// CIR-LABEL: @vbslq_p8(
poly8x16_t test_vbslq_p8(uint8x16_t v1, poly8x16_t v2, poly8x16_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !u8i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !u8i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !u8i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[AND:%.*]] = cir.and %{{.*}}, %{{.*}} : !cir.vector<16 x !s8i>
  // CIR: [[NOT:%.*]] = cir.not %{{.*}} : !cir.vector<16 x !s8i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], %{{.*}} : !cir.vector<16 x !s8i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> {{.*}} [[V2:%.*]], <16 x i8> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[VBSL_I:%.*]] = and <16 x i8> [[V1]], [[V2]]
  // LLVM: [[TMP0:%.*]] = xor <16 x i8> [[V1]], splat (i8 -1)
  // LLVM: [[VBSL1_I:%.*]] = and <16 x i8> [[TMP0]], [[V3]]
  // LLVM: [[VBSL2_I:%.*]] = or <16 x i8> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: ret <16 x i8> [[VBSL2_I]]
  return vbslq_p8(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_p16(
// CIR-LABEL: @vbsl_p16(
poly16x4_t test_vbsl_p16(uint16x4_t v1, poly16x4_t v2, poly16x4_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u16i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u16i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u16i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<4 x !s16i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<4 x !s16i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<4 x !s16i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[V1:%.*]], <4 x i16> {{.*}} [[V2:%.*]], <4 x i16> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <4 x i16> [[V1]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V2]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <4 x i16> [[V3]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <4 x i16>
  // LLVM: [[VBSL3_I:%.*]] = and <4 x i16> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <4 x i16> [[VBSL_I]], splat (i16 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <4 x i16> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <4 x i16> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <4 x i16> [[VBSL5_I]]
  return vbsl_p16(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_p16(
// CIR-LABEL: @vbslq_p16(
poly16x8_t test_vbslq_p16(uint16x8_t v1, poly16x8_t v2, poly16x8_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<8 x !s16i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<8 x !s16i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<8 x !s16i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[V1:%.*]], <8 x i16> {{.*}} [[V2:%.*]], <8 x i16> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <8 x i16> [[V1]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V2]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i16> [[V3]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <8 x i16>
  // LLVM: [[VBSL3_I:%.*]] = and <8 x i16> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <8 x i16> [[VBSL_I]], splat (i16 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <8 x i16> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <8 x i16> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <8 x i16> [[VBSL5_I]]
  return vbslq_p16(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_p64(
// CIR-LABEL: @vbsl_p64(
poly64x1_t test_vbsl_p64(poly64x1_t v1, poly64x1_t v2, poly64x1_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !u64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !u64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !u64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<1 x !s64i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<1 x !s64i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<1 x !s64i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<1 x !s64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[V1:%.*]], <1 x i64> {{.*}} [[V2:%.*]], <1 x i64> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <1 x i64> [[V1]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[V2]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <1 x i64> [[V3]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <1 x i64>
  // LLVM: [[VBSL3_I:%.*]] = and <1 x i64> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <1 x i64> [[VBSL_I]], splat (i64 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <1 x i64> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <1 x i64> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <1 x i64> [[VBSL5_I]]
  return vbsl_p64(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_p64(
// CIR-LABEL: @vbslq_p64(
poly64x2_t test_vbslq_p64(poly64x2_t v1, poly64x2_t v2, poly64x2_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<2 x !s64i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<2 x !s64i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<2 x !s64i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[V1:%.*]], <2 x i64> {{.*}} [[V2:%.*]], <2 x i64> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x i64> [[V1]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[V2]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i64> [[V3]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x i64>
  // LLVM: [[VBSL3_I:%.*]] = and <2 x i64> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP3:%.*]] = xor <2 x i64> [[VBSL_I]], splat (i64 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <2 x i64> [[TMP3]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <2 x i64> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: ret <2 x i64> [[VBSL5_I]]
  return vbslq_p64(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_f64(
// CIR-LABEL: @vbsl_f64(
float64x1_t test_vbsl_f64(uint64x1_t v1, float64x1_t v2, float64x1_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !u64i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !cir.double>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<1 x !cir.double>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<1 x !s64i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<1 x !s64i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<1 x !s64i>
  // CIR: [[OR:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<1 x !s64i>
  // CIR: cir.cast bitcast [[OR]] : !cir.vector<1 x !s64i> -> !cir.vector<1 x !cir.double>

  // LLVM-SAME: <1 x i64> {{.*}} [[V1:%.*]], <1 x double> {{.*}} [[V2:%.*]], <1 x double> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <1 x double> [[V2]] to i64
  // LLVM: [[TMP1:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
  // LLVM: [[TMP2:%.*]] = bitcast <1 x double> [[V3]] to i64
  // LLVM: [[TMP3:%.*]] = insertelement <1 x i64> undef, i64 [[TMP2]], i64 0
  // LLVM: [[TMP4:%.*]] = bitcast <1 x i64> [[V1]] to <8 x i8>
  // LLVM: [[TMP5:%.*]] = bitcast <1 x i64> [[TMP1]] to <8 x i8>
  // LLVM: [[TMP6:%.*]] = bitcast <1 x i64> [[TMP3]] to <8 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <8 x i8> [[TMP4]] to <1 x i64>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <8 x i8> [[TMP5]] to <1 x i64>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <8 x i8> [[TMP6]] to <1 x i64>
  // LLVM: [[VBSL3_I:%.*]] = and <1 x i64> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP7:%.*]] = xor <1 x i64> [[VBSL_I]], splat (i64 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <1 x i64> [[TMP7]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <1 x i64> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: [[TMP8:%.*]] = bitcast <1 x i64> [[VBSL5_I]] to <1 x double>
  // LLVM: ret <1 x double> [[TMP8]]
  return vbsl_f64(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_f64(
// CIR-LABEL: @vbslq_f64(
float64x2_t test_vbslq_f64(uint64x2_t v1, float64x2_t v2, float64x2_t v3) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !cir.double>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !cir.double>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[VAL1:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[VAL2:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<2 x !s64i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<2 x !s64i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<2 x !s64i>
  // CIR: [[OR:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<2 x !s64i>
  // CIR: cir.cast bitcast [[OR]] : !cir.vector<2 x !s64i> -> !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x i64> {{.*}} [[V1:%.*]], <2 x double> {{.*}} [[V2:%.*]], <2 x double> {{.*}} [[V3:%.*]]) {{.*}} {
  // LLVM:      [[TMP0:%.*]] = bitcast <2 x double> [[V2]] to <2 x i64>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x double> [[V3]] to <2 x i64>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i64> [[V1]] to <16 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
  // LLVM: [[VBSL_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x i64>
  // LLVM: [[VBSL1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x i64>
  // LLVM: [[VBSL2_I:%.*]] = bitcast <16 x i8> [[TMP4]] to <2 x i64>
  // LLVM: [[VBSL3_I:%.*]] = and <2 x i64> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: [[TMP5:%.*]] = xor <2 x i64> [[VBSL_I]], splat (i64 -1)
  // LLVM: [[VBSL4_I:%.*]] = and <2 x i64> [[TMP5]], [[VBSL2_I]]
  // LLVM: [[VBSL5_I:%.*]] = or <2 x i64> [[VBSL3_I]], [[VBSL4_I]]
  // LLVM: [[TMP6:%.*]] = bitcast <2 x i64> [[VBSL5_I]] to <2 x double>
  // LLVM: ret <2 x double> [[TMP6]]
  return vbslq_f64(v1, v2, v3);
}

// LLVM-LABEL: @test_vbsl_mf8(
// CIR-LABEL: @vbsl_mf8(
mfloat8x8_t test_vbsl_mf8(uint8x8_t v1, mfloat8x8_t v2, mfloat8x8_t v3) {
  // CIR: [[MASK_PTR:%.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u8i>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.load {{.*}}[[MASK_PTR]] : !cir.ptr<!cir.vector<8 x !s8i>>, !cir.vector<8 x !s8i>
  // CIR: [[VAL1_PTR:%.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !cir.mfp8>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[VAL1:%.*]] = cir.load {{.*}}[[VAL1_PTR]] : !cir.ptr<!cir.vector<8 x !s8i>>, !cir.vector<8 x !s8i>
  // CIR: [[VAL2_PTR:%.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !cir.mfp8>> -> !cir.ptr<!cir.vector<8 x !s8i>>
  // CIR: [[VAL2:%.*]] = cir.load {{.*}}[[VAL2_PTR]] : !cir.ptr<!cir.vector<8 x !s8i>>, !cir.vector<8 x !s8i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<8 x !s8i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<8 x !s8i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<8 x !s8i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<8 x !s8i>
  // CIR: cir.cast bitcast [[RES]] : !cir.vector<8 x !s8i> -> !cir.vector<8 x !cir.mfp8>

  // LLVM-SAME: <8 x i8> {{.*}} [[V1:%.*]], <8 x i8> [[V2:%.*]], <8 x i8> [[V3:%.*]]) {{.*}} {
  // LLVM:      [[VBSL_I:%.*]] = and <8 x i8> [[V1]], [[V2]]
  // LLVM: [[TMP0:%.*]] = xor <8 x i8> [[V1]], splat (i8 -1)
  // LLVM: [[VBSL1_I:%.*]] = and <8 x i8> [[TMP0]], [[V3]]
  // LLVM: [[VBSL2_I:%.*]] = or <8 x i8> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: ret <8 x i8> [[VBSL2_I]]
  return vbsl_mf8(v1, v2, v3);
}

// LLVM-LABEL: @test_vbslq_mf8(
// CIR-LABEL: @vbslq_mf8(
mfloat8x16_t test_vbslq_mf8(uint8x16_t v1, mfloat8x16_t v2, mfloat8x16_t v3) {
  // CIR: [[MASK_PTR:%.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !u8i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[MASK:%.*]] = cir.load {{.*}}[[MASK_PTR]] : !cir.ptr<!cir.vector<16 x !s8i>>, !cir.vector<16 x !s8i>
  // CIR: [[VAL1_PTR:%.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !cir.mfp8>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[VAL1:%.*]] = cir.load {{.*}}[[VAL1_PTR]] : !cir.ptr<!cir.vector<16 x !s8i>>, !cir.vector<16 x !s8i>
  // CIR: [[VAL2_PTR:%.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<16 x !cir.mfp8>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: [[VAL2:%.*]] = cir.load {{.*}}[[VAL2_PTR]] : !cir.ptr<!cir.vector<16 x !s8i>>, !cir.vector<16 x !s8i>
  // CIR: [[AND:%.*]] = cir.and [[MASK]], [[VAL1]] : !cir.vector<16 x !s8i>
  // CIR: [[NOT:%.*]] = cir.not [[MASK]] : !cir.vector<16 x !s8i>
  // CIR: [[AND2:%.*]] = cir.and [[NOT]], [[VAL2]] : !cir.vector<16 x !s8i>
  // CIR: [[RES:%.*]] = cir.or [[AND]], [[AND2]] : !cir.vector<16 x !s8i>
  // CIR: cir.cast bitcast [[RES]] : !cir.vector<16 x !s8i> -> !cir.vector<16 x !cir.mfp8>

  // LLVM-SAME: <16 x i8> {{.*}} [[V1:%.*]], <16 x i8> [[V2:%.*]], <16 x i8> [[V3:%.*]]) {{.*}} {
  // LLVM:      [[VBSL_I:%.*]] = and <16 x i8> [[V1]], [[V2]]
  // LLVM: [[TMP0:%.*]] = xor <16 x i8> [[V1]], splat (i8 -1)
  // LLVM: [[VBSL1_I:%.*]] = and <16 x i8> [[TMP0]], [[V3]]
  // LLVM: [[VBSL2_I:%.*]] = or <16 x i8> [[VBSL_I]], [[VBSL1_I]]
  // LLVM: ret <16 x i8> [[VBSL2_I]]
  return vbslq_mf8(v1, v2, v3);
}

//===------------------------------------------------------===//
// 2.1.4.1 Convearions
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#conversions
//===------------------------------------------------------===//
// ALL-LABEL: @test_vcvt_n_f32_s32(
float32x2_t test_vcvt_n_f32_s32(int32x2_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<31>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxs2fp" %{{.*}}, [[CST]]

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM:    [[VCVT_N1:%.*]] = call <2 x float> @llvm.aarch64.neon.vcvtfxs2fp.v2f32.v2i32(<2 x i32> [[VCVT_N]], i32 31)
// LLVM:    ret <2 x float> [[VCVT_N1]]
  return vcvt_n_f32_s32(a, 31);
}

// ALL-LABEL: @test_vcvtq_n_f32_s32(
// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
float32x4_t test_vcvtq_n_f32_s32(int32x4_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<31>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxs2fp" %{{.*}}, [[CST]]

// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM:    [[VCVT_N1:%.*]] = call <4 x float> @llvm.aarch64.neon.vcvtfxs2fp.v4f32.v4i32(<4 x i32> [[VCVT_N]], i32 31)
// LLVM:    ret <4 x float> [[VCVT_N1]]
  return vcvtq_n_f32_s32(a, 31);
}

// ALL-LABEL: @test_vcvtq_n_f64_s64(
float64x2_t test_vcvtq_n_f64_s64(int64x2_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<50>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxs2fp" %{{.*}}, [[CST]]

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM:    [[VCVT_N1:%.*]] = call <2 x double> @llvm.aarch64.neon.vcvtfxs2fp.v2f64.v2i64(<2 x i64> [[VCVT_N]], i32 50)
// LLVM:    ret <2 x double> [[VCVT_N1]]
  return vcvtq_n_f64_s64(a, 50);
}

// ALL-LABEL: @test_vcvt_n_f32_u32(
float32x2_t test_vcvt_n_f32_u32(uint32x2_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<31>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxu2fp" %{{.*}}, [[CST]]

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM:    [[VCVT_N1:%.*]] = call <2 x float> @llvm.aarch64.neon.vcvtfxu2fp.v2f32.v2i32(<2 x i32> [[VCVT_N]], i32 31)
// LLVM:    ret <2 x float> [[VCVT_N1]]
  return vcvt_n_f32_u32(a, 31);
}

// ALL-LABEL: @test_vcvtq_n_f32_u32(
float32x4_t test_vcvtq_n_f32_u32(uint32x4_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<31>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxu2fp" %{{.*}}, [[CST]]

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM:    [[VCVT_N1:%.*]] = call <4 x float> @llvm.aarch64.neon.vcvtfxu2fp.v4f32.v4i32(<4 x i32> [[VCVT_N]], i32 31)
// LLVM:    ret <4 x float> [[VCVT_N1]]
  return vcvtq_n_f32_u32(a, 31);
}

// ALL-LABEL: @test_vcvtq_n_f64_u64(
float64x2_t test_vcvtq_n_f64_u64(uint64x2_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<50>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxu2fp" %{{.*}}, [[CST]]

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM:    [[VCVT_N1:%.*]] = call <2 x double> @llvm.aarch64.neon.vcvtfxu2fp.v2f64.v2i64(<2 x i64> [[VCVT_N]], i32 50)
// LLVM:    ret <2 x double> [[VCVT_N1]]
  return vcvtq_n_f64_u64(a, 50);
}

// ALL-LABEL: @test_vcvt_n_s32_f32(
int32x2_t test_vcvt_n_s32_f32(float32x2_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<31>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxs" %{{.*}}, [[CST]]

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVT_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.vcvtfp2fxs.v2i32.v2f32(<2 x float> [[VCVT_N]], i32 31)
// LLVM:    ret <2 x i32> [[VCVT_N1]]
  return vcvt_n_s32_f32(a, 31);
}

// ALL-LABEL: @test_vcvtq_n_s32_f32(
int32x4_t test_vcvtq_n_s32_f32(float32x4_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<31>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxs" %{{.*}}, [[CST]]

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVT_N1:%.*]] = call <4 x i32> @llvm.aarch64.neon.vcvtfp2fxs.v4i32.v4f32(<4 x float> [[VCVT_N]], i32 31)
// LLVM:    ret <4 x i32> [[VCVT_N1]]
  return vcvtq_n_s32_f32(a, 31);
}

// ALL-LABEL: @test_vcvtq_n_s64_f64(
int64x2_t test_vcvtq_n_s64_f64(float64x2_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<50>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxs" %{{.*}}, [[CST]]

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVT_N1:%.*]] = call <2 x i64> @llvm.aarch64.neon.vcvtfp2fxs.v2i64.v2f64(<2 x double> [[VCVT_N]], i32 50)
// LLVM:    ret <2 x i64> [[VCVT_N1]]
  return vcvtq_n_s64_f64(a, 50);
}

// ALL-LABEL: @test_vcvt_n_u32_f32(
uint32x2_t test_vcvt_n_u32_f32(float32x2_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<31>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxu" %{{.*}}, [[CST]]

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVT_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.vcvtfp2fxu.v2i32.v2f32(<2 x float> [[VCVT_N]], i32 31)
// LLVM:    ret <2 x i32> [[VCVT_N1]]
  return vcvt_n_u32_f32(a, 31);
}

// ALL-LABEL: @test_vcvtq_n_u32_f32(
uint32x4_t test_vcvtq_n_u32_f32(float32x4_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<31>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxu" %{{.*}}, [[CST]]

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVT_N1:%.*]] = call <4 x i32> @llvm.aarch64.neon.vcvtfp2fxu.v4i32.v4f32(<4 x float> [[VCVT_N]], i32 31)
// LLVM:    ret <4 x i32> [[VCVT_N1]]
  return vcvtq_n_u32_f32(a, 31);
}

// ALL-LABEL: @test_vcvtq_n_u64_f64(
uint64x2_t test_vcvtq_n_u64_f64(float64x2_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<50>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxu" %{{.*}}, [[CST]]

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVT_N1:%.*]] = call <2 x i64> @llvm.aarch64.neon.vcvtfp2fxu.v2i64.v2f64(<2 x double> [[VCVT_N]], i32 50)
// LLVM:    ret <2 x i64> [[VCVT_N1]]
  return vcvtq_n_u64_f64(a, 50);
}

// ALL-LABEL: @test_vcvt_n_s64_f64(
int64x1_t test_vcvt_n_s64_f64(float64x1_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<64>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxs" %{{.*}}, [[CST]]

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__S0_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__S0_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVT_N1:%.*]] = call <1 x i64> @llvm.aarch64.neon.vcvtfp2fxs.v1i64.v1f64(<1 x double> [[VCVT_N]], i32 64)
// LLVM:    ret <1 x i64> [[VCVT_N1]]
  return vcvt_n_s64_f64(a, 64);
}

// ALL-LABEL: @test_vcvt_n_u64_f64(
uint64x1_t test_vcvt_n_u64_f64(float64x1_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<64>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxu" %{{.*}}, [[CST]]

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__S0_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__S0_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVT_N1:%.*]] = call <1 x i64> @llvm.aarch64.neon.vcvtfp2fxu.v1i64.v1f64(<1 x double> [[VCVT_N]], i32 64)
// LLVM:    ret <1 x i64> [[VCVT_N1]]
  return vcvt_n_u64_f64(a, 64);
}

// ALL-LABEL: @test_vcvt_n_f64_s64(
float64x1_t test_vcvt_n_f64_s64(int64x1_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<64>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxs2fp" %{{.*}}, [[CST]]

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM:    [[VCVT_N1:%.*]] = call <1 x double> @llvm.aarch64.neon.vcvtfxs2fp.v1f64.v1i64(<1 x i64> [[VCVT_N]], i32 64)
// LLVM:    ret <1 x double> [[VCVT_N1]]
  return vcvt_n_f64_s64(a, 64);
}

// ALL-LABEL: @test_vcvt_n_f64_u64(
float64x1_t test_vcvt_n_f64_u64(uint64x1_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<64>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxu2fp" %{{.*}}, [[CST]]

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM:    [[VCVT_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM:    [[VCVT_N1:%.*]] = call <1 x double> @llvm.aarch64.neon.vcvtfxu2fp.v1f64.v1i64(<1 x i64> [[VCVT_N]], i32 64)
// LLVM:    ret <1 x double> [[VCVT_N1]]
  return vcvt_n_f64_u64(a, 64);
}

// ALL-LABEL: @test_vcvts_n_f32_s32(
float32_t test_vcvts_n_f32_s32(int32_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<1>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxs2fp" %{{.*}}, [[CST]]

// LLVM-SAME: i32 {{.*}} [[A:%.*]])
// LLVM:    [[VCVTS_N_F32_S32:%.*]] = call float @llvm.aarch64.neon.vcvtfxs2fp.f32.i32(i32 [[A]], i32 1)
// LLVM:    ret float [[VCVTS_N_F32_S32]]
  return vcvts_n_f32_s32(a, 1);
}

// ALL-LABEL: @test_vcvts_n_f32_u32(
float32_t test_vcvts_n_f32_u32(uint32_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<32>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxu2fp" %{{.*}}, [[CST]]

// LLVM-SAME: i32 {{.*}} [[A:%.*]])
// LLVM:    [[VCVTS_N_F32_U32:%.*]] = call float @llvm.aarch64.neon.vcvtfxu2fp.f32.i32(i32 [[A]], i32 32)
// LLVM:    ret float [[VCVTS_N_F32_U32]]
  return vcvts_n_f32_u32(a, 32);
}

// ALL-LABEL: @test_vcvts_n_s32_f32(
int32_t test_vcvts_n_s32_f32(float32_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<1>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxs" %{{.*}}, [[CST]]

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTS_N_S32_F32:%.*]] = call i32 @llvm.aarch64.neon.vcvtfp2fxs.i32.f32(float [[A]], i32 1)
// LLVM:    ret i32 [[VCVTS_N_S32_F32]]
  return (int32_t)vcvts_n_s32_f32(a, 1);
}

// ALL-LABEL: @test_vcvts_n_u32_f32(
uint32_t test_vcvts_n_u32_f32(float32_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<32>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxu" %{{.*}}, [[CST]]

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTS_N_U32_F32:%.*]] = call i32 @llvm.aarch64.neon.vcvtfp2fxu.i32.f32(float [[A]], i32 32)
// LLVM:    ret i32 [[VCVTS_N_U32_F32]]
  return (uint32_t)vcvts_n_u32_f32(a, 32);
}

// ALL-LABEL: @test_vcvtd_n_f64_s64(
float64_t test_vcvtd_n_f64_s64(int64_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<1>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxs2fp" %{{.*}}, [[CST]]

// LLVM-SAME: i64 {{.*}} [[A:%.*]])
// LLVM:    [[VCVTD_N_F64_S64:%.*]] = call double @llvm.aarch64.neon.vcvtfxs2fp.f64.i64(i64 [[A]], i32 1)
// LLVM:    ret double [[VCVTD_N_F64_S64]]
  return vcvtd_n_f64_s64(a, 1);
}

// ALL-LABEL: @test_vcvtd_n_f64_u64(
float64_t test_vcvtd_n_f64_u64(uint64_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<64>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfxu2fp" %{{.*}}, [[CST]]

// LLVM-SAME: i64 {{.*}} [[A:%.*]])
// LLVM:    [[VCVTD_N_F64_U64:%.*]] = call double @llvm.aarch64.neon.vcvtfxu2fp.f64.i64(i64 [[A]], i32 64)
// LLVM:    ret double [[VCVTD_N_F64_U64]]
  return vcvtd_n_f64_u64(a, 64);
}

// ALL-LABEL: @test_vcvtd_n_s64_f64(
int64_t test_vcvtd_n_s64_f64(float64_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<1>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxs" %{{.*}}, [[CST]]

// LLVM-SAME: double {{.*}}[[A:%.*]])
// LLVM:    [[VCVTD_N_S64_F64:%.*]] = call i64 @llvm.aarch64.neon.vcvtfp2fxs.i64.f64(double [[A]], i32 1)
// LLVM:    ret i64 [[VCVTD_N_S64_F64]]
  return (int64_t)vcvtd_n_s64_f64(a, 1);
}

// ALL-LABEL: @test_vcvtd_n_u64_f64(
uint64_t test_vcvtd_n_u64_f64(float64_t a) {
// CIR:     [[CST:%.*]] = cir.const #cir.int<64>
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.vcvtfp2fxu" %{{.*}}, [[CST]]

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTD_N_U64_F64:%.*]] = call i64 @llvm.aarch64.neon.vcvtfp2fxu.i64.f64(double [[A]], i32 64)
// LLVM:    ret i64 [[VCVTD_N_U64_F64]]
  return (uint64_t)vcvtd_n_u64_f64(a, 64);
}

// LLVM-LABEL: @test_vcvt_s32_f32
// CIR-LABEL: @vcvt_s32_f32
int32x2_t test_vcvt_s32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "fptosi.sat

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTZ_I:%.*]] = call <2 x i32> @llvm.fptosi.sat.v2i32.v2f32(<2 x float> [[TMP2]])
// LLVM:    ret <2 x i32> [[VCVTZ_I]]
  return vcvt_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtq_s32_f32
// CIR-LABEL: @vcvtq_s32_f32
int32x4_t test_vcvtq_s32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "fptosi.sat

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTZ_I:%.*]] = call <4 x i32> @llvm.fptosi.sat.v4i32.v4f32(<4 x float> [[TMP2]])
// LLVM:    ret <4 x i32> [[VCVTZ_I]]
  return vcvtq_s32_f32(a);
}

// LLVM-LABEL: @test_vcvt_u32_f32
// CIR-LABEL: @vcvt_u32_f32
uint32x2_t test_vcvt_u32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "fptoui.sat

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTZ_I:%.*]] = call <2 x i32> @llvm.fptoui.sat.v2i32.v2f32(<2 x float> [[TMP2]])
// LLVM:    ret <2 x i32> [[VCVTZ_I]]
  return vcvt_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtq_u32_f32
// CIR-LABEL: @vcvtq_u32_f32
uint32x4_t test_vcvtq_u32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "fptoui.sat

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTZ_I:%.*]] = call <4 x i32> @llvm.fptoui.sat.v4i32.v4f32(<4 x float> [[TMP2]])
// LLVM:    ret <4 x i32> [[VCVTZ_I]]
  return vcvtq_u32_f32(a);
}

// LLVM-LABEL: @test_vcvt_s64_f64
// CIR-LABEL: @vcvt_s64_f64
int64x1_t test_vcvt_s64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "fptosi.sat

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTZ_I:%.*]] = call <1 x i64> @llvm.fptosi.sat.v1i64.v1f64(<1 x double> [[TMP2]])
// LLVM:    ret <1 x i64> [[VCVTZ_I]]
  return vcvt_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtq_s64_f64
// CIR-LABEL: @vcvtq_s64_f64
int64x2_t test_vcvtq_s64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "fptosi.sat

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTZ_I:%.*]] = call <2 x i64> @llvm.fptosi.sat.v2i64.v2f64(<2 x double> [[TMP2]])
// LLVM:    ret <2 x i64> [[VCVTZ_I]]
  return vcvtq_s64_f64(a);
}

// LLVM-LABEL: @test_vcvt_u64_f64
// CIR-LABEL: @vcvt_u64_f64
uint64x1_t test_vcvt_u64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "fptoui.sat

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTZ_I:%.*]] = call <1 x i64> @llvm.fptoui.sat.v1i64.v1f64(<1 x double> [[TMP2]])
// LLVM:    ret <1 x i64> [[VCVTZ_I]]
  return vcvt_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtq_u64_f64
// CIR-LABEL: @vcvtq_u64_f64
uint64x2_t test_vcvtq_u64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "fptoui.sat

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTZ_I:%.*]] = call <2 x i64> @llvm.fptoui.sat.v2i64.v2f64(<2 x double> [[TMP2]])
// LLVM:    ret <2 x i64> [[VCVTZ_I]]
  return vcvtq_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtd_s32_f64
// CIR-LABEL: @vcvtd_s32_f64
int32_t test_vcvtd_s32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "fptosi.sat

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTD_S32_F64_I:%.*]] = call i32 @llvm.fptosi.sat.i32.f64(double [[A]])
// LLVM-NEXT:    ret i32 [[VCVTD_S32_F64_I]]
  return (int32_t)vcvtd_s32_f64(a);
}

// LLVM-LABEL: @test_vcvtd_s64_f64
// CIR-LABEL: @vcvtd_s64_f64
int64_t test_vcvtd_s64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "fptosi.sat

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTD_S64_F64_I:%.*]] = call i64 @llvm.fptosi.sat.i64.f64(double [[A]])
// LLVM-NEXT:    ret i64 [[VCVTD_S64_F64_I]]
  return (int64_t)vcvtd_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtd_u32_f64
// CIR-LABEL: @vcvtd_u32_f64
uint32_t test_vcvtd_u32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "fptoui.sat

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTD_U32_F64_I:%.*]] = call i32 @llvm.fptoui.sat.i32.f64(double [[A]])
// LLVM-NEXT:    ret i32 [[VCVTD_U32_F64_I]]
  return (uint32_t)vcvtd_u32_f64(a);
}

// LLVM-LABEL: @test_vcvtd_u64_f64
// CIR-LABEL: @vcvtd_u64_f64
uint64_t test_vcvtd_u64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "fptoui.sat

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTD_U64_F64_I:%.*]] = call i64 @llvm.fptoui.sat.i64.f64(double [[A]])
// LLVM-NEXT:    ret i64 [[VCVTD_U64_F64_I]]
  return (uint64_t)vcvtd_u64_f64(a);
}

// LLVM-LABEL: @test_vcvts_s32_f32
// CIR-LABEL: @vcvts_s32_f32
int32_t test_vcvts_s32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "fptosi.sat"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTS_S32_F32_I:%.*]] = call i32 @llvm.fptosi.sat.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTS_S32_F32_I]]
  return (int32_t)vcvts_s32_f32(a);
}

// LLVM-LABEL: @test_vcvts_s64_f32
// CIR-LABEL: @vcvts_s64_f32
int64_t test_vcvts_s64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "fptosi.sat"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTS_S64_F32_I:%.*]] = call i64 @llvm.fptosi.sat.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTS_S64_F32_I]]
  return (int64_t)vcvts_s64_f32(a);
}

// LLVM-LABEL: @test_vcvts_u32_f32
// CIR-LABEL: @vcvts_u32_f32
uint32_t test_vcvts_u32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "fptoui.sat

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTS_U32_F32_I:%.*]] = call i32 @llvm.fptoui.sat.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTS_U32_F32_I]]
  return (uint32_t)vcvts_u32_f32(a);
}

// LLVM-LABEL: @test_vcvts_u64_f32
// CIR-LABEL: @vcvts_u64_f32
uint64_t test_vcvts_u64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "fptoui.sat

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTS_U64_F32_I:%.*]] = call i64 @llvm.fptoui.sat.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTS_U64_F32_I]]
  return (uint64_t)vcvts_u64_f32(a);
}

//===------------------------------------------------------===//
// 2.1.4.1 Convearions (truncate to nearest)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#conversions
//
// TODO: Add vcvntd_* variants, e.g. vcvtnd_s32_f64.
//===------------------------------------------------------===//
// LLVM-LABEL: @test_vcvtn_s32_f32(
// CIR-LABEL: @vcvtn_s32_f32(
int32x2_t test_vcvtn_s32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtns"

// LLVM-SAME: <2 x float> noundef [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVTN_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTN1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.fcvtns.v2i32.v2f32(<2 x float> [[VCVTN_I]])
// LLVM:    ret <2 x i32> [[VCVTN1_I]]
  return vcvtn_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtn_u32_f32(
// CIR-LABEL: @vcvtn_u32_f32(
uint32x2_t test_vcvtn_u32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtnu"

// LLVM-SAME: <2 x float> noundef [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVTN_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTN1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.fcvtnu.v2i32.v2f32(<2 x float> [[VCVTN_I]])
// LLVM:    ret <2 x i32> [[VCVTN1_I]]
  return vcvtn_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtnq_s32_f32(
// CIR-LABEL: @vcvtnq_s32_f32(
int32x4_t test_vcvtnq_s32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtns"

// LLVM-SAME: <4 x float> noundef [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTN_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTN1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.fcvtns.v4i32.v4f32(<4 x float> [[VCVTN_I]])
// LLVM:    ret <4 x i32> [[VCVTN1_I]]
  return vcvtnq_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtnq_u32_f32(
// CIR-LABEL: @vcvtnq_u32_f32(
uint32x4_t test_vcvtnq_u32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtnu"

// LLVM-SAME: <4 x float> noundef [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTN_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTN1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.fcvtnu.v4i32.v4f32(<4 x float> [[VCVTN_I]])
// LLVM:    ret <4 x i32> [[VCVTN1_I]]
  return vcvtnq_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtns_s32_f32
// CIR-LABEL: @vcvtns_s32_f32
int32_t test_vcvtns_s32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtns"

// LLVM-SAME: (float noundef [[A:%.*]])
// LLVM:    [[VCVTNS_S32_F32_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtns.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTNS_S32_F32_I]]
  return (int32_t)vcvtns_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtns_s64_f32
// CIR-LABEL: @vcvtns_s64_f32
int64_t test_vcvtns_s64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtns"

// LLVM-SAME: (float noundef [[A:%.*]])
// LLVM:    [[VCVTNS_S64_F32_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtns.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTNS_S64_F32_I]]
  return (int64_t)vcvtns_s64_f32(a);
}

// LLVM-LABEL: @test_vcvtns_u32_f32
// CIR-LABEL: @vcvtns_u32_f32
uint32_t test_vcvtns_u32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtnu"

// LLVM-SAME: (float noundef [[A:%.*]])
// LLVM:    [[VCVTNS_U32_F32_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtnu.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTNS_U32_F32_I]]
  return (uint32_t)vcvtns_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtns_u64_f32
// CIR-LABEL: @vcvtns_u64_f32
uint64_t test_vcvtns_u64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtnu"

// LLVM-SAME: (float noundef [[A:%.*]])
// LLVM:    [[VCVTNS_U64_F32_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtnu.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTNS_U64_F32_I]]
  return (uint64_t)vcvtns_u64_f32(a);
}

// LLVM-LABEL: @test_vcvtn_s64_f64(
// CIR-LABEL: @vcvtn_s64_f64(
int64x1_t test_vcvtn_s64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtns"

// LLVM-SAME: <1 x double> noundef [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVTN_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTN1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.fcvtns.v1i64.v1f64(<1 x double> [[VCVTN_I]])
// LLVM:    ret <1 x i64> [[VCVTN1_I]]
  return vcvtn_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtnq_s64_f64(
// CIR-LABEL: @vcvtnq_s64_f64(
int64x2_t test_vcvtnq_s64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtns"

// LLVM-SAME: <2 x double> noundef [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTN_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTN1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.fcvtns.v2i64.v2f64(<2 x double> [[VCVTN_I]])
// LLVM:    ret <2 x i64> [[VCVTN1_I]]
  return vcvtnq_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtn_u64_f64(
// CIR-LABEL: @vcvtn_u64_f64(
uint64x1_t test_vcvtn_u64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtnu"

// LLVM-SAME: <1 x double> noundef [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVTN_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTN1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.fcvtnu.v1i64.v1f64(<1 x double> [[VCVTN_I]])
// LLVM:    ret <1 x i64> [[VCVTN1_I]]
  return vcvtn_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtnq_u64_f64(
// CIR-LABEL: @vcvtnq_u64_f64(
uint64x2_t test_vcvtnq_u64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtnu"

// LLVM-SAME: <2 x double> noundef [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTN_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTN1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.fcvtnu.v2i64.v2f64(<2 x double> [[VCVTN_I]])
// LLVM:    ret <2 x i64> [[VCVTN1_I]]
  return vcvtnq_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtnd_s64_f64
int64_t test_vcvtnd_s64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtns"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTND_S64_F64_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtns.i64.f64(double [[A]])
// LLVM:    ret i64 [[VCVTND_S64_F64_I]]
  return (int64_t)vcvtnd_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtnd_s32_f64
int32_t test_vcvtnd_s32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtns"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTND_S32_F64_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtns.i32.f64(double [[A]])
// LLVM:    ret i32 [[VCVTND_S32_F64_I]]
  return (int32_t)vcvtnd_s32_f64(a);
}

// LLVM-LABEL: define {{[^@]+}}@test_vcvtnd_u64_f64
uint64_t test_vcvtnd_u64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtnu"

  return (uint64_t)vcvtnd_u64_f64(a);
// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTND_U64_F64_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtnu.i64.f64(double [[A]])
// LLVM:    ret i64 [[VCVTND_U64_F64_I]]
}

// LLVM-LABEL: @test_vcvtnd_u32_f64
uint32_t test_vcvtnd_u32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtnu"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTND_U32_F64_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtnu.i32.f64(double [[A]])
// LLVM:    ret i32 [[VCVTND_U32_F64_I]]
  return (uint32_t)vcvtnd_u32_f64(a);
}

//===------------------------------------------------------===//
// 2.1.4.1 Convearions (round towards minus inf)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#conversions
//===------------------------------------------------------===//
// LLVM-LABEL:  @test_vcvtm_s32_f32
int32x2_t test_vcvtm_s32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtms"

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.fcvtms.v2i32.v2f32(<2 x float> [[VCVTM_I]])
// LLVM:    ret <2 x i32> [[VCVTM1_I]]
  return vcvtm_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtmq_s32_f32(
int32x4_t test_vcvtmq_s32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtms"

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.fcvtms.v4i32.v4f32(<4 x float> [[VCVTM_I]])
// LLVM:    ret <4 x i32> [[VCVTM1_I]]
  return vcvtmq_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtm_u32_f32(
uint32x2_t test_vcvtm_u32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtmu"

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.fcvtmu.v2i32.v2f32(<2 x float> [[VCVTM_I]])
// LLVM:    ret <2 x i32> [[VCVTM1_I]]
  return vcvtm_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtmq_u32_f32(
uint32x4_t test_vcvtmq_u32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtmu"

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.fcvtmu.v4i32.v4f32(<4 x float> [[VCVTM_I]])
// LLVM:    ret <4 x i32> [[VCVTM1_I]]
  return vcvtmq_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtms_s32_f32
int32_t test_vcvtms_s32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtms"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_S32_F32_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtms.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTMS_S32_F32_I]]
  return (int32_t)vcvtms_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtms_s64_f32
int64_t test_vcvtms_s64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtms"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_S64_F32_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtms.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTMS_S64_F32_I]]
  return (int64_t)vcvtms_s64_f32(a);
}

// LLVM-LABEL: @test_vcvtms_u32_f32
uint32_t test_vcvtms_u32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtmu"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_U32_F32_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtmu.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTMS_U32_F32_I]]
  return (uint32_t)vcvtms_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtms_u64_f32
uint64_t test_vcvtms_u64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtmu"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_U64_F32_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtmu.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTMS_U64_F32_I]]
  return (uint64_t)vcvtms_u64_f32(a);
}

// LLVM-LABEL: @test_vcvtm_s64_f64(
int64x1_t test_vcvtm_s64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtms"

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.fcvtms.v1i64.v1f64(<1 x double> [[VCVTM_I]])
// LLVM:    ret <1 x i64> [[VCVTM1_I]]
  return vcvtm_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtmq_s64_f64(
int64x2_t test_vcvtmq_s64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtms"

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.fcvtms.v2i64.v2f64(<2 x double> [[VCVTM_I]])
// LLVM:    ret <2 x i64> [[VCVTM1_I]]
  return vcvtmq_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtm_u64_f64(
uint64x1_t test_vcvtm_u64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtmu"

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.fcvtmu.v1i64.v1f64(<1 x double> [[VCVTM_I]])
// LLVM:    ret <1 x i64> [[VCVTM1_I]]
  return vcvtm_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtmq_u64_f64(
uint64x2_t test_vcvtmq_u64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtmu"

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.fcvtmu.v2i64.v2f64(<2 x double> [[VCVTM_I]])
// LLVM:    ret <2 x i64> [[VCVTM1_I]]
  return vcvtmq_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtmd_s32_f64
int32_t test_vcvtmd_s32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtms"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_S32_F64_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtms.i32.f64(double [[A]])
// LLVM:    ret i32 [[VCVTMD_S32_F64_I]]
  return (int32_t)vcvtmd_s32_f64(a);
}

// LLVM-LABEL: @test_vcvtmd_s64_f64
int64_t test_vcvtmd_s64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtms"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_S64_F64_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtms.i64.f64(double [[A]])
// LLVM:    ret i64 [[VCVTMD_S64_F64_I]]
  return (int64_t)vcvtmd_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtmd_u64_f64
uint64_t test_vcvtmd_u64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtmu"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_U64_F64_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtmu.i64.f64(double [[A]])
// LLVM:    ret i64 [[VCVTMD_U64_F64_I]]
  return (uint64_t)vcvtmd_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtmd_u32_f64
uint32_t test_vcvtmd_u32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtmu"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_U32_F64_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtmu.i32.f64(double [[A]])
// LLVM:    ret i32 [[VCVTMD_U32_F64_I]]
  return (uint32_t)vcvtmd_u32_f64(a);
}

//===------------------------------------------------------===//
// 2.1.4.1 Convearions (round towards plus inf)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#conversions
//===------------------------------------------------------===//
// LLVM-LABEL:  @test_vcvtp_s32_f32
int32x2_t test_vcvtp_s32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtps"

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.fcvtps.v2i32.v2f32(<2 x float> [[VCVTM_I]])
// LLVM:    ret <2 x i32> [[VCVTM1_I]]
  return vcvtp_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtpq_s32_f32(
int32x4_t test_vcvtpq_s32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtps"

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.fcvtps.v4i32.v4f32(<4 x float> [[VCVTM_I]])
// LLVM:    ret <4 x i32> [[VCVTM1_I]]
  return vcvtpq_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtp_u32_f32(
uint32x2_t test_vcvtp_u32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtpu"

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.fcvtpu.v2i32.v2f32(<2 x float> [[VCVTM_I]])
// LLVM:    ret <2 x i32> [[VCVTM1_I]]
  return vcvtp_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtpq_u32_f32(
uint32x4_t test_vcvtpq_u32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtpu"

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.fcvtpu.v4i32.v4f32(<4 x float> [[VCVTM_I]])
// LLVM:    ret <4 x i32> [[VCVTM1_I]]
  return vcvtpq_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtps_s32_f32
int32_t test_vcvtps_s32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtps"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_S32_F32_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtps.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTMS_S32_F32_I]]
  return (int32_t)vcvtps_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtps_s64_f32
int64_t test_vcvtps_s64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtps"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_S64_F32_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtps.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTMS_S64_F32_I]]
  return (int64_t)vcvtps_s64_f32(a);
}

// LLVM-LABEL: @test_vcvtps_u32_f32
uint32_t test_vcvtps_u32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtpu"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_U32_F32_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtpu.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTMS_U32_F32_I]]
  return (uint32_t)vcvtps_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtps_u64_f32
uint64_t test_vcvtps_u64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtpu"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_U64_F32_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtpu.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTMS_U64_F32_I]]
  return (uint64_t)vcvtps_u64_f32(a);
}

// LLVM-LABEL: @test_vcvtp_s64_f64(
int64x1_t test_vcvtp_s64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtps"

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.fcvtps.v1i64.v1f64(<1 x double> [[VCVTM_I]])
// LLVM:    ret <1 x i64> [[VCVTM1_I]]
  return vcvtp_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtpq_s64_f64(
int64x2_t test_vcvtpq_s64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtps"

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.fcvtps.v2i64.v2f64(<2 x double> [[VCVTM_I]])
// LLVM:    ret <2 x i64> [[VCVTM1_I]]
  return vcvtpq_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtp_u64_f64(
uint64x1_t test_vcvtp_u64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtpu"

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.fcvtpu.v1i64.v1f64(<1 x double> [[VCVTM_I]])
// LLVM:    ret <1 x i64> [[VCVTM1_I]]
  return vcvtp_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtpq_u64_f64(
uint64x2_t test_vcvtpq_u64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtpu"

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.fcvtpu.v2i64.v2f64(<2 x double> [[VCVTM_I]])
// LLVM:    ret <2 x i64> [[VCVTM1_I]]
  return vcvtpq_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtpd_s32_f64
int32_t test_vcvtpd_s32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtps"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_S32_F64_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtps.i32.f64(double [[A]])
// LLVM:    ret i32 [[VCVTMD_S32_F64_I]]
  return (int32_t)vcvtpd_s32_f64(a);
}

// LLVM-LABEL: @test_vcvtpd_s64_f64
int64_t test_vcvtpd_s64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtps"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_S64_F64_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtps.i64.f64(double [[A]])
// LLVM:    ret i64 [[VCVTMD_S64_F64_I]]
  return (int64_t)vcvtpd_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtpd_u64_f64
uint64_t test_vcvtpd_u64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtpu"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_U64_F64_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtpu.i64.f64(double [[A]])
// LLVM:    ret i64 [[VCVTMD_U64_F64_I]]
  return (uint64_t)vcvtpd_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtpd_u32_f64
uint32_t test_vcvtpd_u32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtpu"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_U32_F64_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtpu.i32.f64(double [[A]])
// LLVM:    ret i32 [[VCVTMD_U32_F64_I]]
  return (uint32_t)vcvtpd_u32_f64(a);
}

//===------------------------------------------------------===//
// 2.1.4.1 Convearions (nearest away)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#conversions
//===------------------------------------------------------===//
// LLVM-LABEL:  @test_vcvta_s32_f32
int32x2_t test_vcvta_s32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtas"

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.fcvtas.v2i32.v2f32(<2 x float> [[VCVTM_I]])
// LLVM:    ret <2 x i32> [[VCVTM1_I]]
  return vcvta_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtaq_s32_f32(
int32x4_t test_vcvtaq_s32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtas"

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.fcvtas.v4i32.v4f32(<4 x float> [[VCVTM_I]])
// LLVM:    ret <4 x i32> [[VCVTM1_I]]
  return vcvtaq_s32_f32(a);
}

// LLVM-LABEL: @test_vcvta_u32_f32(
uint32x2_t test_vcvta_u32_f32(float32x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtau"

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.fcvtau.v2i32.v2f32(<2 x float> [[VCVTM_I]])
// LLVM:    ret <2 x i32> [[VCVTM1_I]]
  return vcvta_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtaq_u32_f32(
uint32x4_t test_vcvtaq_u32_f32(float32x4_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtau"

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[VCVTM1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.fcvtau.v4i32.v4f32(<4 x float> [[VCVTM_I]])
// LLVM:    ret <4 x i32> [[VCVTM1_I]]
  return vcvtaq_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtas_s32_f32
int32_t test_vcvtas_s32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtas"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_S32_F32_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtas.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTMS_S32_F32_I]]
  return (int32_t)vcvtas_s32_f32(a);
}

// LLVM-LABEL: @test_vcvtas_s64_f32
int64_t test_vcvtas_s64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtas"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_S64_F32_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtas.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTMS_S64_F32_I]]
  return (int64_t)vcvtas_s64_f32(a);
}

// LLVM-LABEL: @test_vcvtas_u32_f32
uint32_t test_vcvtas_u32_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtau"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_U32_F32_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtau.i32.f32(float [[A]])
// LLVM:    ret i32 [[VCVTMS_U32_F32_I]]
  return (uint32_t)vcvtas_u32_f32(a);
}

// LLVM-LABEL: @test_vcvtas_u64_f32
uint64_t test_vcvtas_u64_f32(float32_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtau"

// LLVM-SAME: float {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMS_U64_F32_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtau.i64.f32(float [[A]])
// LLVM:    ret i64 [[VCVTMS_U64_F32_I]]
  return (uint64_t)vcvtas_u64_f32(a);
}

// LLVM-LABEL: @test_vcvta_s64_f64(
int64x1_t test_vcvta_s64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtas"

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.fcvtas.v1i64.v1f64(<1 x double> [[VCVTM_I]])
// LLVM:    ret <1 x i64> [[VCVTM1_I]]
  return vcvta_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtaq_s64_f64(
int64x2_t test_vcvtaq_s64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtas"

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.fcvtas.v2i64.v2f64(<2 x double> [[VCVTM_I]])
// LLVM:    ret <2 x i64> [[VCVTM1_I]]
  return vcvtaq_s64_f64(a);
}

// LLVM-LABEL: @test_vcvta_u64_f64(
uint64x1_t test_vcvta_u64_f64(float64x1_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtau"

// LLVM-SAME: <1 x double> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
// LLVM:    [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
// LLVM:    [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.fcvtau.v1i64.v1f64(<1 x double> [[VCVTM_I]])
// LLVM:    ret <1 x i64> [[VCVTM1_I]]
  return vcvta_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtaq_u64_f64(
uint64x2_t test_vcvtaq_u64_f64(float64x2_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtau"

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTM_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTM1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.fcvtau.v2i64.v2f64(<2 x double> [[VCVTM_I]])
// LLVM:    ret <2 x i64> [[VCVTM1_I]]
  return vcvtaq_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtad_s32_f64
int32_t test_vcvtad_s32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtas"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_S32_F64_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtas.i32.f64(double [[A]])
// LLVM:    ret i32 [[VCVTMD_S32_F64_I]]
  return (int32_t)vcvtad_s32_f64(a);
}

// LLVM-LABEL: @test_vcvtad_s64_f64
int64_t test_vcvtad_s64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtas"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_S64_F64_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtas.i64.f64(double [[A]])
// LLVM:    ret i64 [[VCVTMD_S64_F64_I]]
  return (int64_t)vcvtad_s64_f64(a);
}

// LLVM-LABEL: @test_vcvtad_u64_f64
uint64_t test_vcvtad_u64_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtau"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_U64_F64_I:%.*]] = call i64 @llvm.aarch64.neon.fcvtau.i64.f64(double [[A]])
// LLVM:    ret i64 [[VCVTMD_U64_F64_I]]
  return (uint64_t)vcvtad_u64_f64(a);
}

// LLVM-LABEL: @test_vcvtad_u32_f64
uint32_t test_vcvtad_u32_f64(float64_t a) {
// CIR:     cir.call_llvm_intrinsic "aarch64.neon.fcvtau"

// LLVM-SAME: double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTMD_U32_F64_I:%.*]] = call i32 @llvm.aarch64.neon.fcvtau.i32.f64(double [[A]])
// LLVM:    ret i32 [[VCVTMD_U32_F64_I]]
  return (uint32_t)vcvtad_u32_f64(a);
}

//===------------------------------------------------------===//
// 2.1.4.1 Convearions (int to float)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#conversions
//===------------------------------------------------------===//
// LLVM-LABEL: @test_vcvt_f32_s32(
// CIR-LABEL: @vcvt_f32_s32(
float32x2_t test_vcvt_f32_s32(int32x2_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM:    [[VCVT_I:%.*]] = sitofp <2 x i32> [[TMP1]] to <2 x float>
// LLVM:    ret <2 x float> [[VCVT_I]]
  return vcvt_f32_s32(a);
}

// LLVM-LABEL: @test_vcvtq_f32_s32(
// CIR-LABEL: @vcvtq_f32_s32(
float32x4_t test_vcvtq_f32_s32(int32x4_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM:    [[VCVT_I:%.*]] = sitofp <4 x i32> [[TMP1]] to <4 x float>
// LLVM:    ret <4 x float> [[VCVT_I]]
  return vcvtq_f32_s32(a);
}

// LLVM-LABEL: @test_vcvt_f32_u32(
// CIR-LABEL: @vcvt_f32_u32(
float32x2_t test_vcvt_f32_u32(uint32x2_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM:    [[VCVT_I:%.*]] = uitofp <2 x i32> [[TMP1]] to <2 x float>
// LLVM:    ret <2 x float> [[VCVT_I]]
  return vcvt_f32_u32(a);
}

// LLVM-LABEL: @test_vcvtq_f32_u32(
// CIR-LABEL: @vcvtq_f32_u32(
float32x4_t test_vcvtq_f32_u32(uint32x4_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM:    [[VCVT_I:%.*]] = uitofp <4 x i32> [[TMP1]] to <4 x float>
// LLVM:    ret <4 x float> [[VCVT_I]]
  return vcvtq_f32_u32(a);
}

// LLVM-LABEL: @test_vcvts_f32_s32(
// CIR-LABEL: @vcvts_f32_s32(
float32_t test_vcvts_f32_s32(int32_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: i32 {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = sitofp i32 [[A]] to float
// LLVM:    ret float [[TMP0]]
  return vcvts_f32_s32(a);
}

// LLVM-LABEL: @test_vcvts_f32_u32(
// CIR-LABEL: @vcvts_f32_u32(
float32_t test_vcvts_f32_u32(uint32_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: i32 {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = uitofp i32 [[A]] to float
// LLVM:    ret float [[TMP0]]
  return vcvts_f32_u32(a);
}

// LLVM-LABEL: @test_vcvt_f64_s64(
// CIR-LABEL: @vcvt_f64_s64(
float64x1_t test_vcvt_f64_s64(int64x1_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM:    [[VCVT_I:%.*]] = sitofp <1 x i64> [[TMP1]] to <1 x double>
// LLVM:    ret <1 x double> [[VCVT_I]]
  return vcvt_f64_s64(a);
}

// LLVM-LABEL: @test_vcvtq_f64_s64(
// CIR-LABEL: @vcvtq_f64_s64(
float64x2_t test_vcvtq_f64_s64(int64x2_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM:    [[VCVT_I:%.*]] = sitofp <2 x i64> [[TMP1]] to <2 x double>
// LLVM:    ret <2 x double> [[VCVT_I]]
  return vcvtq_f64_s64(a);
}

// LLVM-LABEL: @test_vcvt_f64_u64(
// CIR-LABEL: @vcvt_f64_u64(
float64x1_t test_vcvt_f64_u64(uint64x1_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM:    [[VCVT_I:%.*]] = uitofp <1 x i64> [[TMP1]] to <1 x double>
// LLVM:    ret <1 x double> [[VCVT_I]]
  return vcvt_f64_u64(a);
}

// LLVM-LABEL: @test_vcvtq_f64_u64(
// CIR-LABEL: @vcvtq_f64_u64(
float64x2_t test_vcvtq_f64_u64(uint64x2_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM:    [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM:    [[VCVT_I:%.*]] = uitofp <2 x i64> [[TMP1]] to <2 x double>
// LLVM:    ret <2 x double> [[VCVT_I]]
  return vcvtq_f64_u64(a);
}

// LLVM-LABEL: @test_vcvtd_f64_s64(
// CIR-LABEL: @vcvtd_f64_s64(
float64_t test_vcvtd_f64_s64(int64_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: i64 {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = sitofp i64 [[A]] to double
// LLVM:    ret double [[TMP0]]
  return vcvtd_f64_s64(a);
}

// LLVM-LABEL: @test_vcvtd_f64_u64(
// CIR-LABEL: @vcvtd_f64_u64(
float64_t test_vcvtd_f64_u64(uint64_t a) {
// CIR:  cir.cast int_to_float

// LLVM-SAME: i64 {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = uitofp i64 [[A]] to double
// LLVM:    ret double [[TMP0]]
  return vcvtd_f64_u64(a);
}

//===------------------------------------------------------===//
// 2.1.4.1 Convearions (float width conversion)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#conversions
//===------------------------------------------------------===//
// LLVM-LABEL: @test_vcvt_f16_f32(
// CIR-LABEL: @vcvt_f16_f32(
float16x4_t test_vcvt_f16_f32(float32x4_t a) {
// CIR:  cir.cast floating

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[TMP3:%.*]] = fptrunc <4 x float> [[TMP2]] to <4 x half>
// LLVM:    ret <4 x half> [[TMP3]]
  return vcvt_f16_f32(a);
}

// LLVM-LABEL: @test_vcvt_high_f16_f32(
// CIR-LABEL: @vcvt_high_f16_f32(
float16x8_t test_vcvt_high_f16_f32(float16x4_t a, float32x4_t b) {
// CIR:  cir.call @vcvt_f16_f32
// CIR: cir.call @vcombine_f16

// LLVM-SAME: <4 x half> {{.*}} [[A:%.*]], <4 x float> {{.*}} [[B:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[B]] to <4 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
// LLVM:    [[TMP3:%.*]] = fptrunc <4 x float> [[TMP2]] to <4 x half>
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <4 x half> [[A]], <4 x half> [[TMP3]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
// LLVM:    ret <8 x half> [[SHUFFLE_I]]
  return vcvt_high_f16_f32(a, b);
}

// LLVM-LABEL: @test_vcvt_f32_f64(
// CIR-LABEL: @vcvt_f32_f64(
float32x2_t test_vcvt_f32_f64(float64x2_t a) {
// CIR:  cir.cast floating

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVT_I:%.*]] = fptrunc <2 x double> [[TMP2]] to <2 x float>
// LLVM:    ret <2 x float> [[VCVT_I]]
  return vcvt_f32_f64(a);
}

// LLVM-LABEL: @test_vcvt_high_f32_f64(
// CIR-LABEL: @vcvt_high_f32_f64(
float32x4_t test_vcvt_high_f32_f64(float32x2_t a, float64x2_t b) {
// CIR:  cir.call @vcvt_f32_f64
// CIR: cir.call @vcombine_f32

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]], <2 x double> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[B]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVT_I_I:%.*]] = fptrunc <2 x double> [[TMP2]] to <2 x float>
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <2 x float> [[A]], <2 x float> [[VCVT_I_I]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
// LLVM:    ret <4 x float> [[SHUFFLE_I]]
  return vcvt_high_f32_f64(a, b);
}

// LLVM-LABEL: @test_vcvt_f32_f16(
// CIR-LABEL: @vcvt_f32_f16(
float32x4_t test_vcvt_f32_f16(float16x4_t a) {
// CIR:  cir.cast floating

// LLVM-SAME: <4 x half> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x half> [[A]] to <4 x i16>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i16> [[TMP0]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x half>
// LLVM:    [[TMP3:%.*]] = fpext <4 x half> [[TMP2]] to <4 x float>
// LLVM:    ret <4 x float> [[TMP3]]
  return vcvt_f32_f16(a);
}

// LLVM-LABEL: @test_vcvt_high_f32_f16(
// CIR-LABEL: @vcvt_high_f32_f16(
float32x4_t test_vcvt_high_f32_f16(float16x8_t a) {
// CIR: cir.call @vget_high_f16
// CIR:  cir.call @vcvt_f32_f16

// LLVM-SAME: <8 x half> {{.*}} [[A:%.*]])
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <8 x half> [[A]], <8 x half> [[A]], <4 x i32> <i32 4, i32 5, i32 6, i32 7>
// LLVM:    [[TMP0:%.*]] = bitcast <4 x half> [[SHUFFLE_I]] to <4 x i16>
// LLVM:    [[TMP1:%.*]] = bitcast <4 x i16> [[TMP0]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x half>
// LLVM:    [[TMP3:%.*]] = fpext <4 x half> [[TMP2]] to <4 x float>
// LLVM:    ret <4 x float> [[TMP3]]
  return vcvt_high_f32_f16(a);
}

// LLVM-LABEL: @test_vcvt_f64_f32(
// CIR-LABEL: @vcvt_f64_f32(
float64x2_t test_vcvt_f64_f32(float32x2_t a) {
// CIR:  cir.cast floating

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVT_I:%.*]] = fpext <2 x float> [[TMP2]] to <2 x double>
// LLVM:    ret <2 x double> [[VCVT_I]]
  return vcvt_f64_f32(a);
}

// LLVM-LABEL: @test_vcvt_high_f64_f32(
// CIR-LABEL: @vcvt_high_f64_f32(
float64x2_t test_vcvt_high_f64_f32(float32x4_t a) {
// CIR: cir.call @vget_high_f32
// CIR:  cir.call @vcvt_f64_f32

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <4 x float> [[A]], <4 x float> [[A]], <2 x i32> <i32 2, i32 3>
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[SHUFFLE_I]] to <2 x i32>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM:    [[TMP2:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
// LLVM:    [[VCVT_I_I:%.*]] = fpext <2 x float> [[TMP2]] to <2 x double>
// LLVM:    ret <2 x double> [[VCVT_I_I]]
  return vcvt_high_f64_f32(a);
}

// LLVM-LABEL: @test_vcvtx_f32_f64(
// CIR-LABEL: @vcvtx_f32_f64(
float32x2_t test_vcvtx_f32_f64(float64x2_t a) {
// CIR:  cir.call_llvm_intrinsic "aarch64.neon.fcvtxn"

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTX_F32_V_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTX_F32_V1_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fcvtxn.v2f32.v2f64(<2 x double> [[VCVTX_F32_V_I]])
// LLVM:    ret <2 x float> [[VCVTX_F32_V1_I]]
  return vcvtx_f32_f64(a);
}

// LLVM-LABEL: @test_vcvtxd_f32_f64
// CIR-LABEL: @vcvtxd_f32_f64
float32_t test_vcvtxd_f32_f64(float64_t a) {
// CIR:  cir.call_llvm_intrinsic "aarch64.sisd.fcvtxn"

// LLVM-SAME: (double {{.*}} [[A:%.*]])
// LLVM:    [[VCVTXD_F32_F64_I:%.*]] = call float @llvm.aarch64.sisd.fcvtxn(double [[A]])
// LLVM:    ret float [[VCVTXD_F32_F64_I]]
  return (float32_t)vcvtxd_f32_f64(a);
}

// LLVM-LABEL: @test_vcvtx_high_f32_f64(
// CIR-LABEL: @vcvtx_high_f32_f64(
float32x4_t test_vcvtx_high_f32_f64(float32x2_t a, float64x2_t b) {
// CIR: cir.call @vcvtx_f32_f64
// CIR: cir.call @vcombine_f32

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]], <2 x double> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[B]] to <2 x i64>
// LLVM:    [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM:    [[VCVTX_F32_V_I_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
// LLVM:    [[VCVTX_F32_V1_I_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fcvtxn.v2f32.v2f64(<2 x double> [[VCVTX_F32_V_I_I]])
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <2 x float> [[A]], <2 x float> [[VCVTX_F32_V1_I_I]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
// LLVM:    ret <4 x float> [[SHUFFLE_I]]
  return vcvtx_high_f32_f64(a, b);
}

//===------------------------------------------------------===//
// 2.1.3.2.3 Vector shift right and accumulate
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-shift-right-and-accumulate
//===------------------------------------------------------===//

// ALL-LABEL: @test_vsra_n_s8(
int8x8_t test_vsra_n_s8(int8x8_t a, int8x8_t b) {
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]], <8 x i8> {{.*}}[[B:%.*]])
// LLVM: [[VSRA_N:%.*]] = ashr <8 x i8> [[B]], splat (i8 3)
// LLVM: [[TMP0:%.*]] = add <8 x i8> [[A]], [[VSRA_N]]
// LLVM: ret <8 x i8> [[TMP0]]
  return vsra_n_s8(a, b, 3);
}

// ALL-LABEL: @test_vsra_n_s16(
int16x4_t test_vsra_n_s16(int16x4_t a, int16x4_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]], <4 x i16> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT: [[VSRA_N:%.*]] = ashr <4 x i16> [[TMP3]], splat (i16 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <4 x i16> [[TMP2]], [[VSRA_N]]
// LLVM: ret <4 x i16> [[TMP4]]
  return vsra_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vsra_n_s32(
int32x2_t test_vsra_n_s32(int32x2_t a, int32x2_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]], <2 x i32> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT: [[VSRA_N:%.*]] = ashr <2 x i32> [[TMP3]], splat (i32 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <2 x i32> [[TMP2]], [[VSRA_N]]
// LLVM: ret <2 x i32> [[TMP4]]
  return vsra_n_s32(a, b, 3);
}

// ALL-LABEL: @test_vsraq_n_s8(
int8x16_t test_vsraq_n_s8(int8x16_t a, int8x16_t b) {
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]], <16 x i8> {{.*}}[[B:%.*]])
// LLVM: [[VSRA_N:%.*]] = ashr <16 x i8> [[B]], splat (i8 3)
// LLVM: [[TMP0:%.*]] = add <16 x i8> [[A]], [[VSRA_N]]
// LLVM: ret <16 x i8> [[TMP0]]
  return vsraq_n_s8(a, b, 3);
}

// ALL-LABEL: @test_vsraq_n_s16(
int16x8_t test_vsraq_n_s16(int16x8_t a, int16x8_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]], <8 x i16> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT: [[VSRA_N:%.*]] = ashr <8 x i16> [[TMP3]], splat (i16 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <8 x i16> [[TMP2]], [[VSRA_N]]
// LLVM: ret <8 x i16> [[TMP4]]
  return vsraq_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vsraq_n_s32(
int32x4_t test_vsraq_n_s32(int32x4_t a, int32x4_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]], <4 x i32> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT: [[VSRA_N:%.*]] = ashr <4 x i32> [[TMP3]], splat (i32 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <4 x i32> [[TMP2]], [[VSRA_N]]
// LLVM: ret <4 x i32> [[TMP4]]
  return vsraq_n_s32(a, b, 3);
}

// ALL-LABEL: @test_vsraq_n_s64(
int64x2_t test_vsraq_n_s64(int64x2_t a, int64x2_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]], <2 x i64> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM-NEXT: [[VSRA_N:%.*]] = ashr <2 x i64> [[TMP3]], splat (i64 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <2 x i64> [[TMP2]], [[VSRA_N]]
// LLVM: ret <2 x i64> [[TMP4]]
  return vsraq_n_s64(a, b, 3);
}

// ALL-LABEL: @test_vsra_n_u8(
uint8x8_t test_vsra_n_u8(uint8x8_t a, uint8x8_t b) {
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]], <8 x i8> {{.*}}[[B:%.*]])
// LLVM: [[VSRA_N:%.*]] = lshr <8 x i8> [[B]], splat (i8 3)
// LLVM: [[TMP0:%.*]] = add <8 x i8> [[A]], [[VSRA_N]]
// LLVM: ret <8 x i8> [[TMP0]]
  return vsra_n_u8(a, b, 3);
}

// ALL-LABEL: @test_vsra_n_u16(
uint16x4_t test_vsra_n_u16(uint16x4_t a, uint16x4_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]], <4 x i16> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT: [[VSRA_N:%.*]] = lshr <4 x i16> [[TMP3]], splat (i16 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <4 x i16> [[TMP2]], [[VSRA_N]]
// LLVM: ret <4 x i16> [[TMP4]]
  return vsra_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vsra_n_u32(
uint32x2_t test_vsra_n_u32(uint32x2_t a, uint32x2_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]], <2 x i32> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT: [[VSRA_N:%.*]] = lshr <2 x i32> [[TMP3]], splat (i32 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <2 x i32> [[TMP2]], [[VSRA_N]]
// LLVM: ret <2 x i32> [[TMP4]]
  return vsra_n_u32(a, b, 3);
}

// ALL-LABEL: @test_vsraq_n_u8(
uint8x16_t test_vsraq_n_u8(uint8x16_t a, uint8x16_t b) {
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]], <16 x i8> {{.*}}[[B:%.*]])
// LLVM: [[VSRA_N:%.*]] = lshr <16 x i8> [[B]], splat (i8 3)
// LLVM: [[TMP0:%.*]] = add <16 x i8> [[A]], [[VSRA_N]]
// LLVM: ret <16 x i8> [[TMP0]]
  return vsraq_n_u8(a, b, 3);
}

// ALL-LABEL: @test_vsraq_n_u16(
uint16x8_t test_vsraq_n_u16(uint16x8_t a, uint16x8_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]], <8 x i16> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT: [[VSRA_N:%.*]] = lshr <8 x i16> [[TMP3]], splat (i16 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <8 x i16> [[TMP2]], [[VSRA_N]]
// LLVM: ret <8 x i16> [[TMP4]]
  return vsraq_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vsraq_n_u32(
uint32x4_t test_vsraq_n_u32(uint32x4_t a, uint32x4_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]], <4 x i32> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT: [[VSRA_N:%.*]] = lshr <4 x i32> [[TMP3]], splat (i32 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <4 x i32> [[TMP2]], [[VSRA_N]]
// LLVM: ret <4 x i32> [[TMP4]]
  return vsraq_n_u32(a, b, 3);
}

// ALL-LABEL: @test_vsraq_n_u64(
uint64x2_t test_vsraq_n_u64(uint64x2_t a, uint64x2_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]], <2 x i64> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM-NEXT: [[VSRA_N:%.*]] = lshr <2 x i64> [[TMP3]], splat (i64 3)
// LLVM-NEXT: [[TMP4:%.*]] = add <2 x i64> [[TMP2]], [[VSRA_N]]
// LLVM: ret <2 x i64> [[TMP4]]
  return vsraq_n_u64(a, b, 3);
}

// ALL-LABEL: @test_vsra_n_s64(
int64x1_t test_vsra_n_s64(int64x1_t a, int64x1_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]], <1 x i64> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM-NEXT: [[VSRA_N:%.*]] = ashr <1 x i64> [[TMP3]], splat (i64 1)
// LLVM-NEXT: [[TMP4:%.*]] = add <1 x i64> [[TMP2]], [[VSRA_N]]
// LLVM: ret <1 x i64> [[TMP4]]
  return vsra_n_s64(a, b, 1);
}

// ALL-LABEL: @test_vsra_n_u64(
uint64x1_t test_vsra_n_u64(uint64x1_t a, uint64x1_t b) {
// CIR: cir.cast bitcast
// CIR: cir.vec.splat
// CIR: cir.shift(right,
// CIR: cir.add

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]], <1 x i64> {{.*}}[[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM-NEXT: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM-NEXT: [[TMP2:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM-NEXT: [[TMP3:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM-NEXT: [[VSRA_N:%.*]] = lshr <1 x i64> [[TMP3]], splat (i64 1)
// LLVM-NEXT: [[TMP4:%.*]] = add <1 x i64> [[TMP2]], [[VSRA_N]]
// LLVM: ret <1 x i64> [[TMP4]]
  return vsra_n_u64(a, b, 1);
}

// ALL-LABEL: @test_vsrad_n_s64(
int64_t test_vsrad_n_s64(int64_t a, int64_t b) {
// CIR: [[SHR:%.*]] = cir.shift(right, %{{.*}} : !s64i, %{{.*}} : !s64i) -> !s64i
// CIR: cir.add %{{.*}}, [[SHR]] : !s64i

// LLVM-SAME: i64 {{.*}}[[A:%.*]], i64 {{.*}}[[B:%.*]])
// LLVM: [[SHRD_N:%.*]] = ashr i64 [[B]], 63
// LLVM: [[TMP0:%.*]] = add i64 [[A]], [[SHRD_N]]
// LLVM: ret i64 [[TMP0]]
  return (int64_t)vsrad_n_s64(a, b, 63);
}

// ALL-LABEL: @test_vsrad_n_u64(
uint64_t test_vsrad_n_u64(uint64_t a, uint64_t b) {
// CIR: [[SHR:%.*]] = cir.shift(right, %{{.*}} : !u64i, %{{.*}} : !u64i) -> !u64i
// CIR: cir.add %{{.*}}, [[SHR]] : !u64i

// LLVM-SAME: i64 {{.*}}[[A:%.*]], i64 {{.*}}[[B:%.*]])
// LLVM: [[SHRD_N:%.*]] = lshr i64 [[B]], 63
// LLVM: [[TMP0:%.*]] = add i64 [[A]], [[SHRD_N]]
// LLVM: ret i64 [[TMP0]]
  return (uint64_t)vsrad_n_u64(a, b, 63);
}

// ALL-LABEL: @test_vsrad_n_u64_2(
uint64_t test_vsrad_n_u64_2(uint64_t a, uint64_t b) {
// CIR-NOT: cir.shift
// CIR-NOT: cir.add
// CIR: cir.return

// LLVM-SAME: i64 {{.*}}[[A:%.*]], i64 {{.*}}[[B:%.*]])
// LLVM: ret i64 [[A]]
  return (uint64_t)vsrad_n_u64(a, b, 64);
}

//===------------------------------------------------------===//
// 2.1.3.2.4 Vector rounding shift right and accumulate
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-rounding-shift-right-and-accumulate
//===------------------------------------------------------===//

// ALL-LABEL: @test_vrsra_n_s8(
int8x8_t test_vrsra_n_s8(int8x8_t a, int8x8_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s8i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s8i, !cir.vector<8 x !s8i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, [[SHIFT]] : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>
  // CIR: [[RES:%.*]] = cir.add %{{.*}}, [[RSH]] : !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[RSH:%.*]] = call <8 x i8> @llvm.aarch64.neon.srshl.v8i8(<8 x i8> [[B]], <8 x i8> splat (i8 -1))
  // LLVM: [[RES:%.*]] = add <8 x i8> [[A]], [[RSH]]
  // LLVM: ret <8 x i8> [[RES]]
  return vrsra_n_s8(a, b, 1);
}

// ALL-LABEL: @test_vrsraq_n_s8(
int8x16_t test_vrsraq_n_s8(int8x16_t a, int8x16_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s8i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s8i, !cir.vector<16 x !s8i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, [[SHIFT]] : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>
  // CIR: [[RES:%.*]] = cir.add %{{.*}}, [[RSH]] : !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[RSH:%.*]] = call <16 x i8> @llvm.aarch64.neon.srshl.v16i8(<16 x i8> [[B]], <16 x i8> splat (i8 -1))
  // LLVM: [[RES:%.*]] = add <16 x i8> [[A]], [[RSH]]
  // LLVM: ret <16 x i8> [[RES]]
  return vrsraq_n_s8(a, b, 1);
}

// ALL-LABEL: @test_vrsra_n_s16(
int16x4_t test_vrsra_n_s16(int16x4_t a, int16x4_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s16i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s16i, !cir.vector<4 x !s16i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, [[SHIFT]] : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <8 x i8> [[B_RAW]] to <4 x i16>
  // LLVM: [[RSH:%.*]] = call <4 x i16> @llvm.aarch64.neon.srshl.v4i16(<4 x i16> [[B_CAST]], <4 x i16> splat (i16 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <8 x i8> [[A_RAW]] to <4 x i16>
  // LLVM: [[RES:%.*]] = add <4 x i16> [[A_CAST]], [[RSH]]
  // LLVM: ret <4 x i16> [[RES]]
  return vrsra_n_s16(a, b, 1);
}

// ALL-LABEL: @test_vrsraq_n_s16(
int16x8_t test_vrsraq_n_s16(int16x8_t a, int16x8_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s16i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s16i, !cir.vector<8 x !s16i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, [[SHIFT]] : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <16 x i8> [[B_RAW]] to <8 x i16>
  // LLVM: [[RSH:%.*]] = call <8 x i16> @llvm.aarch64.neon.srshl.v8i16(<8 x i16> [[B_CAST]], <8 x i16> splat (i16 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <16 x i8> [[A_RAW]] to <8 x i16>
  // LLVM: [[RES:%.*]] = add <8 x i16> [[A_CAST]], [[RSH]]
  // LLVM: ret <8 x i16> [[RES]]
  return vrsraq_n_s16(a, b, 1);
}

// ALL-LABEL: @test_vrsra_n_s32(
int32x2_t test_vrsra_n_s32(int32x2_t a, int32x2_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s32i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s32i, !cir.vector<2 x !s32i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, [[SHIFT]] : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <8 x i8> [[B_RAW]] to <2 x i32>
  // LLVM: [[RSH:%.*]] = call <2 x i32> @llvm.aarch64.neon.srshl.v2i32(<2 x i32> [[B_CAST]], <2 x i32> splat (i32 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <8 x i8> [[A_RAW]] to <2 x i32>
  // LLVM: [[RES:%.*]] = add <2 x i32> [[A_CAST]], [[RSH]]
  // LLVM: ret <2 x i32> [[RES]]
  return vrsra_n_s32(a, b, 1);
}

// ALL-LABEL: @test_vrsraq_n_s32(
int32x4_t test_vrsraq_n_s32(int32x4_t a, int32x4_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s32i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s32i, !cir.vector<4 x !s32i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, [[SHIFT]] : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <16 x i8> [[B_RAW]] to <4 x i32>
  // LLVM: [[RSH:%.*]] = call <4 x i32> @llvm.aarch64.neon.srshl.v4i32(<4 x i32> [[B_CAST]], <4 x i32> splat (i32 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <16 x i8> [[A_RAW]] to <4 x i32>
  // LLVM: [[RES:%.*]] = add <4 x i32> [[A_CAST]], [[RSH]]
  // LLVM: ret <4 x i32> [[RES]]
  return vrsraq_n_s32(a, b, 1);
}

// ALL-LABEL: @test_vrsra_n_s64(
int64x1_t test_vrsra_n_s64(int64x1_t a, int64x1_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s64i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s64i, !cir.vector<1 x !s64i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, [[SHIFT]] : (!cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !s64i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<1 x !s64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <8 x i8> [[B_RAW]] to <1 x i64>
  // LLVM: [[RSH:%.*]] = call <1 x i64> @llvm.aarch64.neon.srshl.v1i64(<1 x i64> [[B_CAST]], <1 x i64> splat (i64 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <8 x i8> [[A_RAW]] to <1 x i64>
  // LLVM: [[RES:%.*]] = add <1 x i64> [[A_CAST]], [[RSH]]
  // LLVM: ret <1 x i64> [[RES]]
  return vrsra_n_s64(a, b, 1);
}

// ALL-LABEL: @test_vrsraq_n_s64(
int64x2_t test_vrsraq_n_s64(int64x2_t a, int64x2_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s64i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s64i, !cir.vector<2 x !s64i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, [[SHIFT]] : (!cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <16 x i8> [[B_RAW]] to <2 x i64>
  // LLVM: [[RSH:%.*]] = call <2 x i64> @llvm.aarch64.neon.srshl.v2i64(<2 x i64> [[B_CAST]], <2 x i64> splat (i64 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <16 x i8> [[A_RAW]] to <2 x i64>
  // LLVM: [[RES:%.*]] = add <2 x i64> [[A_CAST]], [[RSH]]
  // LLVM: ret <2 x i64> [[RES]]
  return vrsraq_n_s64(a, b, 1);
}

// ALL-LABEL: @test_vrsra_n_u8(
uint8x8_t test_vrsra_n_u8(uint8x8_t a, uint8x8_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s8i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s8i, !cir.vector<8 x !s8i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, [[SHIFT]] : (!cir.vector<8 x !u8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !u8i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<8 x !u8i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[RSH:%.*]] = call <8 x i8> @llvm.aarch64.neon.urshl.v8i8(<8 x i8> [[B]], <8 x i8> splat (i8 -1))
  // LLVM: [[RES:%.*]] = add <8 x i8> [[A]], [[RSH]]
  // LLVM: ret <8 x i8> [[RES]]
  return vrsra_n_u8(a, b, 1);
}

// ALL-LABEL: @test_vrsraq_n_u8(
uint8x16_t test_vrsraq_n_u8(uint8x16_t a, uint8x16_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s8i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s8i, !cir.vector<16 x !s8i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, [[SHIFT]] : (!cir.vector<16 x !u8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !u8i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<16 x !u8i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[RSH:%.*]] = call <16 x i8> @llvm.aarch64.neon.urshl.v16i8(<16 x i8> [[B]], <16 x i8> splat (i8 -1))
  // LLVM: [[RES:%.*]] = add <16 x i8> [[A]], [[RSH]]
  // LLVM: ret <16 x i8> [[RES]]
  return vrsraq_n_u8(a, b, 1);
}

// ALL-LABEL: @test_vrsra_n_u16(
uint16x4_t test_vrsra_n_u16(uint16x4_t a, uint16x4_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s16i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s16i, !cir.vector<4 x !s16i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, [[SHIFT]] : (!cir.vector<4 x !u16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !u16i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !u16i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <8 x i8> [[B_RAW]] to <4 x i16>
  // LLVM: [[RSH:%.*]] = call <4 x i16> @llvm.aarch64.neon.urshl.v4i16(<4 x i16> [[B_CAST]], <4 x i16> splat (i16 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <8 x i8> [[A_RAW]] to <4 x i16>
  // LLVM: [[RES:%.*]] = add <4 x i16> [[A_CAST]], [[RSH]]
  // LLVM: ret <4 x i16> [[RES]]
  return vrsra_n_u16(a, b, 1);
}

// ALL-LABEL: @test_vrsraq_n_u16(
uint16x8_t test_vrsraq_n_u16(uint16x8_t a, uint16x8_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s16i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s16i, !cir.vector<8 x !s16i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, [[SHIFT]] : (!cir.vector<8 x !u16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !u16i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<8 x !u16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <16 x i8> [[B_RAW]] to <8 x i16>
  // LLVM: [[RSH:%.*]] = call <8 x i16> @llvm.aarch64.neon.urshl.v8i16(<8 x i16> [[B_CAST]], <8 x i16> splat (i16 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <16 x i8> [[A_RAW]] to <8 x i16>
  // LLVM: [[RES:%.*]] = add <8 x i16> [[A_CAST]], [[RSH]]
  // LLVM: ret <8 x i16> [[RES]]
  return vrsraq_n_u16(a, b, 1);
}

// ALL-LABEL: @test_vrsra_n_u32(
uint32x2_t test_vrsra_n_u32(uint32x2_t a, uint32x2_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s32i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s32i, !cir.vector<2 x !s32i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, [[SHIFT]] : (!cir.vector<2 x !u32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !u32i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !u32i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <8 x i8> [[B_RAW]] to <2 x i32>
  // LLVM: [[RSH:%.*]] = call <2 x i32> @llvm.aarch64.neon.urshl.v2i32(<2 x i32> [[B_CAST]], <2 x i32> splat (i32 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <8 x i8> [[A_RAW]] to <2 x i32>
  // LLVM: [[RES:%.*]] = add <2 x i32> [[A_CAST]], [[RSH]]
  // LLVM: ret <2 x i32> [[RES]]
  return vrsra_n_u32(a, b, 1);
}

// ALL-LABEL: @test_vrsraq_n_u32(
uint32x4_t test_vrsraq_n_u32(uint32x4_t a, uint32x4_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s32i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s32i, !cir.vector<4 x !s32i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, [[SHIFT]] : (!cir.vector<4 x !u32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !u32i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <16 x i8> [[B_RAW]] to <4 x i32>
  // LLVM: [[RSH:%.*]] = call <4 x i32> @llvm.aarch64.neon.urshl.v4i32(<4 x i32> [[B_CAST]], <4 x i32> splat (i32 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <16 x i8> [[A_RAW]] to <4 x i32>
  // LLVM: [[RES:%.*]] = add <4 x i32> [[A_CAST]], [[RSH]]
  // LLVM: ret <4 x i32> [[RES]]
  return vrsraq_n_u32(a, b, 1);
}

// ALL-LABEL: @test_vrsra_n_u64(
uint64x1_t test_vrsra_n_u64(uint64x1_t a, uint64x1_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s64i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s64i, !cir.vector<1 x !s64i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, [[SHIFT]] : (!cir.vector<1 x !u64i>, !cir.vector<1 x !s64i>) -> !cir.vector<1 x !u64i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<1 x !u64i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<1 x !u64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <8 x i8> [[B_RAW]] to <1 x i64>
  // LLVM: [[RSH:%.*]] = call <1 x i64> @llvm.aarch64.neon.urshl.v1i64(<1 x i64> [[B_CAST]], <1 x i64> splat (i64 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <8 x i8> [[A_RAW]] to <1 x i64>
  // LLVM: [[RES:%.*]] = add <1 x i64> [[A_CAST]], [[RSH]]
  // LLVM: ret <1 x i64> [[RES]]
  return vrsra_n_u64(a, b, 1);
}

// ALL-LABEL: @test_vrsraq_n_u64(
uint64x2_t test_vrsraq_n_u64(uint64x2_t a, uint64x2_t b) {
  // CIR: [[C_M1:%.*]] = cir.const #cir.int<-1> : !s64i
  // CIR: [[SHIFT:%.*]] = cir.vec.splat [[C_M1]] : !s64i, !cir.vector<2 x !s64i>
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, [[SHIFT]] : (!cir.vector<2 x !u64i>, !cir.vector<2 x !s64i>) -> !cir.vector<2 x !u64i>
  // CIR: [[A:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !u64i>
  // CIR: [[RES:%.*]] = cir.add [[A]], [[RSH]] : !cir.vector<2 x !u64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[A_RAW:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[B_RAW:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[B_CAST:%.*]] = bitcast <16 x i8> [[B_RAW]] to <2 x i64>
  // LLVM: [[RSH:%.*]] = call <2 x i64> @llvm.aarch64.neon.urshl.v2i64(<2 x i64> [[B_CAST]], <2 x i64> splat (i64 -1))
  // LLVM: [[A_CAST:%.*]] = bitcast <16 x i8> [[A_RAW]] to <2 x i64>
  // LLVM: [[RES:%.*]] = add <2 x i64> [[A_CAST]], [[RSH]]
  // LLVM: ret <2 x i64> [[RES]]
  return vrsraq_n_u64(a, b, 1);
}

// ALL-LABEL: @test_vrsrad_n_s64(
int64_t test_vrsrad_n_s64(int64_t a, int64_t b) {
  // CIR: [[SHIFT:%.*]] = cir.const #cir.int<-63> : !s64i
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, [[SHIFT]] : (!s64i, !s64i) -> !s64i
  // CIR: [[RES:%.*]] = cir.add %{{.*}}, [[RSH]] : !s64i

  // LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[RSH:%.*]] = call i64 @llvm.aarch64.neon.srshl.i64(i64 [[B]], i64 -63)
  // LLVM: [[RES:%.*]] = add i64 [[A]], [[RSH]]
  // LLVM: ret i64 [[RES]]
  return (int64_t)vrsrad_n_s64(a, b, 63);
}

// ALL-LABEL: @test_vrsrad_n_u64(
uint64_t test_vrsrad_n_u64(uint64_t a, uint64_t b) {
  // CIR: [[SHIFT:%.*]] = cir.const #cir.int<-63> : !s64i
  // CIR: [[RSH:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, [[SHIFT]] : (!u64i, !s64i) -> !u64i
  // CIR: [[RES:%.*]] = cir.add %{{.*}}, [[RSH]] : !u64i

  // LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]]) {{.*}} {
  // LLVM: [[RSH:%.*]] = call i64 @llvm.aarch64.neon.urshl.i64(i64 [[B]], i64 -63)
  // LLVM: [[RES:%.*]] = add i64 [[A]], [[RSH]]
  // LLVM: ret i64 [[RES]]
  return (uint64_t)vrsrad_n_u64(a, b, 63);
}

//===------------------------------------------------------===//
// 2.1.1.13.4. Minimum across vector
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#minimum-across-vector
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vminv_s8(
// CIR-LABEL: @vminv_s8(
int8_t test_vminv_s8(int8x8_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.smin" %{{.*}} : (!cir.vector<8 x !s8i>) -> !s8i
// CIR: cir.return %{{.*}} : !s8i

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VMINV_S8_I:%.*]] = call i8 @llvm.vector.reduce.smin.v8i8(<8 x i8> [[A]])
// LLVM-NEXT:    ret i8 [[VMINV_S8_I]]
  return vminv_s8(a);
}

// LLVM-LABEL: @test_vminvq_s8(
// CIR-LABEL: @vminvq_s8(
int8_t test_vminvq_s8(int8x16_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.smin" %{{.*}} : (!cir.vector<16 x !s8i>) -> !s8i
// CIR: cir.return %{{.*}} : !s8i

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VMINVQ_S8_I:%.*]] = call i8 @llvm.vector.reduce.smin.v16i8(<16 x i8> [[A]])
// LLVM-NEXT:    ret i8 [[VMINVQ_S8_I]]
  return vminvq_s8(a);
}

// LLVM-LABEL: @test_vminv_s16(
// CIR-LABEL: @vminv_s16(
int16_t test_vminv_s16(int16x4_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.smin" %{{.*}} : (!cir.vector<4 x !s16i>) -> !s16i
// CIR: cir.return %{{.*}} : !s16i

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VMINV_S16_I:%.*]] = call i16 @llvm.vector.reduce.smin.v4i16(<4 x i16> [[A]])
// LLVM-NEXT:    ret i16 [[VMINV_S16_I]]
  return vminv_s16(a);
}

// LLVM-LABEL: @test_vminvq_s16(
// CIR-LABEL: @vminvq_s16(
int16_t test_vminvq_s16(int16x8_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.smin" %{{.*}} : (!cir.vector<8 x !s16i>) -> !s16i
// CIR: cir.return %{{.*}} : !s16i

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VMINVQ_S16_I:%.*]] = call i16 @llvm.vector.reduce.smin.v8i16(<8 x i16> [[A]])
// LLVM-NEXT:    ret i16 [[VMINVQ_S16_I]]
  return vminvq_s16(a);
}

// LLVM-LABEL: @test_vminv_s32(
// CIR-LABEL: @vminv_s32(
int32_t test_vminv_s32(int32x2_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.smin" %{{.*}} : (!cir.vector<2 x !s32i>) -> !s32i
// CIR: cir.return %{{.*}} : !s32i

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VMINV_S32_I:%.*]] = call i32 @llvm.vector.reduce.smin.v2i32(<2 x i32> [[A]])
// LLVM-NEXT:    ret i32 [[VMINV_S32_I]]
  return vminv_s32(a);
}

// LLVM-LABEL: @test_vminvq_s32(
// CIR-LABEL: @vminvq_s32(
int32_t test_vminvq_s32(int32x4_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.smin" %{{.*}} : (!cir.vector<4 x !s32i>) -> !s32i
// CIR: cir.return %{{.*}} : !s32i

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VMINVQ_S32_I:%.*]] = call i32 @llvm.vector.reduce.smin.v4i32(<4 x i32> [[A]])
// LLVM-NEXT:    ret i32 [[VMINVQ_S32_I]]
  return vminvq_s32(a);
}

// LLVM-LABEL: @test_vminv_u8(
// CIR-LABEL: @vminv_u8(
uint8_t test_vminv_u8(uint8x8_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.umin" %{{.*}} : (!cir.vector<8 x !u8i>) -> !u8i
// CIR: cir.return %{{.*}} : !u8i

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VMINV_U8_I:%.*]] = call i8 @llvm.vector.reduce.umin.v8i8(<8 x i8> [[A]])
// LLVM-NEXT:    ret i8 [[VMINV_U8_I]]
  return vminv_u8(a);
}

// LLVM-LABEL: @test_vminvq_u8(
// CIR-LABEL: @vminvq_u8(
uint8_t test_vminvq_u8(uint8x16_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.umin" %{{.*}} : (!cir.vector<16 x !u8i>) -> !u8i
// CIR: cir.return %{{.*}} : !u8i

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VMINVQ_U8_I:%.*]] = call i8 @llvm.vector.reduce.umin.v16i8(<16 x i8> [[A]])
// LLVM-NEXT:    ret i8 [[VMINVQ_U8_I]]
  return vminvq_u8(a);
}

// LLVM-LABEL: @test_vminv_u16(
// CIR-LABEL: @vminv_u16(
uint16_t test_vminv_u16(uint16x4_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.umin" %{{.*}} : (!cir.vector<4 x !u16i>) -> !u16i
// CIR: cir.return %{{.*}} : !u16i

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VMINV_U16_I:%.*]] = call i16 @llvm.vector.reduce.umin.v4i16(<4 x i16> [[A]])
// LLVM-NEXT:    ret i16 [[VMINV_U16_I]]
  return vminv_u16(a);
}

// LLVM-LABEL: @test_vminvq_u16(
// CIR-LABEL: @vminvq_u16(
uint16_t test_vminvq_u16(uint16x8_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.umin" %{{.*}} : (!cir.vector<8 x !u16i>) -> !u16i
// CIR: cir.return %{{.*}} : !u16i

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VMINVQ_U16_I:%.*]] = call i16 @llvm.vector.reduce.umin.v8i16(<8 x i16> [[A]])
// LLVM-NEXT:    ret i16 [[VMINVQ_U16_I]]
  return vminvq_u16(a);
}

// LLVM-LABEL: @test_vminv_u32(
// CIR-LABEL: @vminv_u32(
uint32_t test_vminv_u32(uint32x2_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.umin" %{{.*}} : (!cir.vector<2 x !u32i>) -> !u32i
// CIR: cir.return %{{.*}} : !u32i

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VMINV_U32_I:%.*]] = call i32 @llvm.vector.reduce.umin.v2i32(<2 x i32> [[A]])
// LLVM-NEXT:    ret i32 [[VMINV_U32_I]]
  return vminv_u32(a);
}

// LLVM-LABEL: @test_vminvq_u32(
// CIR-LABEL: @vminvq_u32(
uint32_t test_vminvq_u32(uint32x4_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.umin" %{{.*}} : (!cir.vector<4 x !u32i>) -> !u32i
// CIR: cir.return %{{.*}} : !u32i

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VMINVQ_U32_I:%.*]] = call i32 @llvm.vector.reduce.umin.v4i32(<4 x i32> [[A]])
// LLVM-NEXT:    ret i32 [[VMINVQ_U32_I]]
  return vminvq_u32(a);
}

// LLVM-LABEL: @test_vminv_f32(
// CIR-LABEL: @vminv_f32(
float32_t test_vminv_f32(float32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminv" %{{.*}} : (!cir.vector<2 x !cir.float>) -> !cir.float
// CIR: cir.return %{{.*}} : !cir.float

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VMINV_F32_I:%.*]] = call float @llvm.aarch64.neon.fminv.f32.v2f32(<2 x float> [[A]])
// LLVM-NEXT:    ret float [[VMINV_F32_I]]
  return vminv_f32(a);
}

// LLVM-LABEL: @test_vminvq_f32(
// CIR-LABEL: @vminvq_f32(
float32_t test_vminvq_f32(float32x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminv" %{{.*}} : (!cir.vector<4 x !cir.float>) -> !cir.float
// CIR: cir.return %{{.*}} : !cir.float

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VMINVQ_F32_I:%.*]] = call float @llvm.aarch64.neon.fminv.f32.v4f32(<4 x float> [[A]])
// LLVM-NEXT:    ret float [[VMINVQ_F32_I]]
  return vminvq_f32(a);
}

// LLVM-LABEL: @test_vminvq_f64(
// CIR-LABEL: @vminvq_f64(
float64_t test_vminvq_f64(float64x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminv" %{{.*}} : (!cir.vector<2 x !cir.double>) -> !cir.double
// CIR: cir.return %{{.*}} : !cir.double

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[VMINVQ_F64_I:%.*]] = call double @llvm.aarch64.neon.fminv.f64.v2f64(<2 x double> [[A]])
// LLVM-NEXT:    ret double [[VMINVQ_F64_I]]
  return vminvq_f64(a);
}

//===------------------------------------------------------===//
// 2.1.1.13.6. Minimum across vector (IEEE754)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#markdown-toc-maximum-across-vector-ieee754
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vminnmv_f32(
// CIR-LABEL: @vminnmv_f32(
float32_t test_vminnmv_f32(float32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnmv" %{{.*}} : (!cir.vector<2 x !cir.float>) -> !cir.float
// CIR: cir.return %{{.*}} : !cir.float

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VMINNMV_F32_I:%.*]] = call float @llvm.aarch64.neon.fminnmv.f32.v2f32(<2 x float> [[A]])
// LLVM-NEXT:    ret float [[VMINNMV_F32_I]]
  return vminnmv_f32(a);
}

// LLVM-LABEL: @test_vminnmvq_f32(
// CIR-LABEL: @vminnmvq_f32(
float32_t test_vminnmvq_f32(float32x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnmv" %{{.*}} : (!cir.vector<4 x !cir.float>) -> !cir.float
// CIR: cir.return %{{.*}} : !cir.float

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VMINNMVQ_F32_I:%.*]] = call float @llvm.aarch64.neon.fminnmv.f32.v4f32(<4 x float> [[A]])
// LLVM-NEXT:    ret float [[VMINNMVQ_F32_I]]
  return vminnmvq_f32(a);
}

// LLVM-LABEL: @test_vminnmvq_f64(
// CIR-LABEL: @vminnmvq_f64(
float64_t test_vminnmvq_f64(float64x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fminnmv" %{{.*}} : (!cir.vector<2 x !cir.double>) -> !cir.double
// CIR: cir.return %{{.*}} : !cir.double

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[VMINNMVQ_F64_I:%.*]] = call double @llvm.aarch64.neon.fminnmv.f64.v2f64(<2 x double> [[A]])
// LLVM-NEXT:    ret double [[VMINNMVQ_F64_I]]
  return vminnmvq_f64(a);
}

//===----------------------------------------------------------------------===//
// 2.1.3.2.2 Vector rounding shift right
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-rounding-shift-right
//===----------------------------------------------------------------------===//
// ALL-LABEL: @test_vrshr_n_s8(
int8x8_t test_vrshr_n_s8(int8x8_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" {{%.*}}, {{%.*}}

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
// LLVM: [[VRSHR_N:%.*]] = call <8 x i8> @llvm.aarch64.neon.srshl.v8i8(<8 x i8> [[A]], <8 x i8> splat (i8 -3))
// LLVM: ret <8 x i8> [[VRSHR_N]]
  return vrshr_n_s8(a, 3);
}

// ALL-LABEL: @test_vrshr_n_s16(
int16x4_t test_vrshr_n_s16(int16x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" {{%.*}}, {{%.*}}

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM:    [[VRSHR_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM:    [[VRSHR_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.srshl.v4i16(<4 x i16> [[VRSHR_N]], <4 x i16> splat (i16 -3))
// LLVM:    ret <4 x i16> [[VRSHR_N1]]
  return vrshr_n_s16(a, 3);
}

// ALL-LABEL: @test_vrshr_n_s32(
int32x2_t test_vrshr_n_s32(int32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <2 x i32> {{.*}} [[A:%.*]])
// CHECK:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// CHECK:    [[VRSHR_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// CHECK:    [[VRSHR_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.srshl.v2i32(<2 x i32> [[VRSHR_N]], <2 x i32> splat (i32 -3))
// CHECK:    ret <2 x i32> [[VRSHR_N1]]
  return vrshr_n_s32(a, 3);
}

// ALL-LABEL: @test_vrshr_n_s64(
int64x1_t test_vrshr_n_s64(int64x1_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <16 x i8> {{.*}} [[A:%.*]])
// CHECK:    [[VRSHR_N:%.*]] = call <16 x i8> @llvm.aarch64.neon.srshl.v16i8(<16 x i8> [[A]], <16 x i8> splat (i8 -3))
// CHECK:    ret <16 x i8> [[VRSHR_N]]
  return vrshr_n_s64(a, 1);
}

// ALL-LABEL: @test_vrshr_n_u8(
uint8x8_t test_vrshr_n_u8(uint8x8_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <8 x i8> {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[VRSHR_N:%.*]] = call <8 x i8> @llvm.aarch64.neon.urshl.v8i8(<8 x i8> [[A]], <8 x i8> splat (i8 -3))
// CHECK-NEXT:    ret <8 x i8> [[VRSHR_N]]
  return vrshr_n_u8(a, 3);
}

// ALL-LABEL: @test_vrshr_n_u16(
uint16x4_t test_vrshr_n_u16(uint16x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <4 x i16> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// CHECK-NEXT:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// CHECK-NEXT:    [[VRSHR_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// CHECK-NEXT:    [[VRSHR_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.urshl.v4i16(<4 x i16> [[VRSHR_N]], <4 x i16> splat (i16 -3))
// CHECK-NEXT:    ret <4 x i16> [[VRSHR_N1]]
  return vrshr_n_u16(a, 3);
}

// ALL-LABEL: @test_vrshr_n_u32(
uint32x2_t test_vrshr_n_u32(uint32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <2 x i32> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// CHECK-NEXT:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// CHECK-NEXT:    [[VRSHR_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// CHECK-NEXT:    [[VRSHR_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.urshl.v2i32(<2 x i32> [[VRSHR_N]], <2 x i32> splat (i32 -3))
// CHECK-NEXT:    ret <2 x i32> [[VRSHR_N1]]
  return vrshr_n_u32(a, 3);
}

// ALL-LABEL: @test_vrshr_n_u64(
uint64x1_t test_vrshr_n_u64(uint64x1_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <1 x i64> {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// CHECK-NEXT:    [[VRSHR_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// CHECK-NEXT:    [[VRSHR_N1:%.*]] = call <1 x i64> @llvm.aarch64.neon.urshl.v1i64(<1 x i64> [[VRSHR_N]], <1 x i64> splat (i64 -1))
// CHECK-NEXT:    ret <1 x i64> [[VRSHR_N1]]
  return vrshr_n_u64(a, 1);
}

// ALL-LABEL: @test_vrshrq_n_s8(
int8x16_t test_vrshrq_n_s8(int8x16_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <16 x i8> {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[VRSHR_N:%.*]] = call <16 x i8> @llvm.aarch64.neon.srshl.v16i8(<16 x i8> [[A]], <16 x i8> splat (i8 -3))
// CHECK-NEXT:    ret <16 x i8> [[VRSHR_N]]
  return vrshrq_n_s8(a, 3);
}

// ALL-LABEL: @test_vrshrq_n_s16(
int16x8_t test_vrshrq_n_s16(int16x8_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <8 x i16> {{.*}} [[A:%.*]]) #[[ATTR0]] {
// CHECK-NEXT:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// CHECK-NEXT:    [[VRSHR_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// CHECK-NEXT:    [[VRSHR_N1:%.*]] = call <8 x i16> @llvm.aarch64.neon.srshl.v8i16(<8 x i16> [[VRSHR_N]], <8 x i16> splat (i16 -3))
// CHECK-NEXT:    ret <8 x i16> [[VRSHR_N1]]
  return vrshrq_n_s16(a, 3);
}

// ALL-LABEL: @test_vrshrq_n_s32(
int32x4_t test_vrshrq_n_s32(int32x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <4 x i32> {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// CHECK-NEXT:    [[VRSHR_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// CHECK-NEXT:    [[VRSHR_N1:%.*]] = call <4 x i32> @llvm.aarch64.neon.srshl.v4i32(<4 x i32> [[VRSHR_N]], <4 x i32> splat (i32 -3))
// CHECK-NEXT:    ret <4 x i32> [[VRSHR_N1]]
  return vrshrq_n_s32(a, 3);
}

// ALL-LABEL: @test_vrshrq_n_s64(
int64x2_t test_vrshrq_n_s64(int64x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <2 x i64> {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// CHECK-NEXT:    [[VRSHR_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// CHECK-NEXT:    [[VRSHR_N1:%.*]] = call <2 x i64> @llvm.aarch64.neon.srshl.v2i64(<2 x i64> [[VRSHR_N]], <2 x i64> splat (i64 -3))
// CHECK-NEXT:    ret <2 x i64> [[VRSHR_N1]]
  return vrshrq_n_s64(a, 3);
}

// ALL-LABEL: @test_vrshrq_n_u8(
uint8x16_t test_vrshrq_n_u8(uint8x16_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <16 x i8> {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[VRSHR_N:%.*]] = call <16 x i8> @llvm.aarch64.neon.urshl.v16i8(<16 x i8> [[A]], <16 x i8> splat (i8 -3))
// CHECK-NEXT:    ret <16 x i8> [[VRSHR_N]]
  return vrshrq_n_u8(a, 3);
}

// ALL-LABEL: @test_vrshrq_n_u16(
uint16x8_t test_vrshrq_n_u16(uint16x8_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <8 x i16> {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// CHECK-NEXT:    [[VRSHR_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// CHECK-NEXT:    [[VRSHR_N1:%.*]] = call <8 x i16> @llvm.aarch64.neon.urshl.v8i16(<8 x i16> [[VRSHR_N]], <8 x i16> splat (i16 -3))
// CHECK-NEXT:    ret <8 x i16> [[VRSHR_N1]]
  return vrshrq_n_u16(a, 3);
}

// ALL-LABEL: @test_vrshrq_n_u32(
uint32x4_t test_vrshrq_n_u32(uint32x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <4 x i32> {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// CHECK-NEXT:    [[VRSHR_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// CHECK-NEXT:    ret <4 x i32> [[VRSHR_N1]]
  return vrshrq_n_u32(a, 3);
}

// ALL-LABEL: @test_vrshrq_n_u64(
uint64x2_t test_vrshrq_n_u64(uint64x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" {{%.*}}, {{%.*}}

// CHECK-SAME: <2 x i64> {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// CHECK-NEXT:    [[VRSHR_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// CHECK-NEXT:    [[VRSHR_N1:%.*]] = call <2 x i64> @llvm.aarch64.neon.urshl.v2i64(<2 x i64> [[VRSHR_N]], <2 x i64> splat (i64 -3))
// CHECK-NEXT:    ret <2 x i64> [[VRSHR_N1]]
  return vrshrq_n_u64(a, 3);
}

// vrshrd_n_* (scalar 64-bit)
// ALL-LABEL: @test_vrshrd_n_s64(
int64_t test_vrshrd_n_s64(int64_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" {{%.*}}, {{%.*}}

// CHECK-SAME: i64 {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[VRSHR_N:%.*]] = call i64 @llvm.aarch64.neon.srshl.i64(i64 [[A]], i64 -63)
// CHECK-NEXT:    ret i64 [[VRSHR_N]]
  return (int64_t)vrshrd_n_s64(a, 63);
}

// ALL-LABEL: @test_vrshrd_n_u64(
uint64_t test_vrshrd_n_u64(uint64_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" {{%.*}}, {{%.*}}

// CHECK-SAME: i64 {{.*}} [[A:%.*]])
// CHECK-NEXT:    [[VRSHR_N:%.*]] = call i64 @llvm.aarch64.neon.urshl.i64(i64 [[A]], i64 -63)
  return (uint64_t)vrshrd_n_u64(a, 63);
}

//===----------------------------------------------------------------------===//
// 2.1.1.13.1 Addition across vector
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#addition-across-vector
//===----------------------------------------------------------------------===//

// LLVM-LABEL: @test_vaddv_s8(
// CIR-LABEL: @vaddv_s8(
int8_t test_vaddv_s8(int8x8_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<8 x !s8i>) -> !s8i

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VADDV_I:%.*]] = call i8 @llvm.vector.reduce.add.v8i8(<8 x i8> [[A]])
// LLVM-NEXT:    ret i8 [[VADDV_I]]
  return vaddv_s8(a);
}

// LLVM-LABEL: @test_vaddvq_s8(
// CIR-LABEL: @vaddvq_s8(
int8_t test_vaddvq_s8(int8x16_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<16 x !s8i>) -> !s8i

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_I:%.*]] = call i8 @llvm.vector.reduce.add.v16i8(<16 x i8> [[A]])
// LLVM-NEXT:    ret i8 [[VADDVQ_I]]
  return vaddvq_s8(a);
}

// LLVM-LABEL: @test_vaddv_s16(
// CIR-LABEL: @vaddv_s16(
int16_t test_vaddv_s16(int16x4_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<4 x !s16i>) -> !s16i

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VADDV_I:%.*]] = call i16 @llvm.vector.reduce.add.v4i16(<4 x i16> [[A]])
// LLVM-NEXT:    ret i16 [[VADDV_I]]
  return vaddv_s16(a);
}

// LLVM-LABEL: @test_vaddvq_s16(
// CIR-LABEL: @vaddvq_s16(
int16_t test_vaddvq_s16(int16x8_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<8 x !s16i>) -> !s16i

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_I:%.*]] = call i16 @llvm.vector.reduce.add.v8i16(<8 x i16> [[A]])
// LLVM-NEXT:    ret i16 [[VADDVQ_I]]
  return vaddvq_s16(a);
}

// LLVM-LABEL: @test_vaddv_s32(
// CIR-LABEL: @vaddv_s32(
int32_t test_vaddv_s32(int32x2_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<2 x !s32i>) -> !s32i

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VADDV_I:%.*]] = call i32 @llvm.vector.reduce.add.v2i32(<2 x i32> [[A]])
// LLVM-NEXT:    ret i32 [[VADDV_I]]
  return vaddv_s32(a);
}

// LLVM-LABEL: @test_vaddvq_s32(
// CIR-LABEL: @vaddvq_s32(
int32_t test_vaddvq_s32(int32x4_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<4 x !s32i>) -> !s32i

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_I:%.*]] = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> [[A]])
// LLVM-NEXT:    ret i32 [[VADDVQ_I]]
  return vaddvq_s32(a);
}

// LLVM-LABEL: @test_vaddvq_s64(
// CIR-LABEL: @vaddvq_s64(
int64_t test_vaddvq_s64(int64x2_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<2 x !s64i>) -> !s64i

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_I:%.*]] = call i64 @llvm.vector.reduce.add.v2i64(<2 x i64> [[A]])
// LLVM-NEXT:    ret i64 [[VADDVQ_I]]
  return vaddvq_s64(a);
}

// LLVM-LABEL: @test_vaddv_u8(
// CIR-LABEL: @vaddv_u8(
uint8_t test_vaddv_u8(uint8x8_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<8 x !u8i>) -> !u8i

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VADDV_I:%.*]] = call i8 @llvm.vector.reduce.add.v8i8(<8 x i8> [[A]])
// LLVM-NEXT:    ret i8 [[VADDV_I]]
  return vaddv_u8(a);
}

// LLVM-LABEL: @test_vaddvq_u8(
// CIR-LABEL: @vaddvq_u8(
uint8_t test_vaddvq_u8(uint8x16_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<16 x !u8i>) -> !u8i

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_I:%.*]] = call i8 @llvm.vector.reduce.add.v16i8(<16 x i8> [[A]])
// LLVM-NEXT:    ret i8 [[VADDVQ_I]]
  return vaddvq_u8(a);
}

// LLVM-LABEL: @test_vaddv_u16(
// CIR-LABEL: @vaddv_u16(
uint16_t test_vaddv_u16(uint16x4_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<4 x !u16i>) -> !u16i

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VADDV_I:%.*]] = call i16 @llvm.vector.reduce.add.v4i16(<4 x i16> [[A]])
// LLVM-NEXT:    ret i16 [[VADDV_I]]
  return vaddv_u16(a);
}

// LLVM-LABEL: @test_vaddvq_u16(
// CIR-LABEL: @vaddvq_u16(
uint16_t test_vaddvq_u16(uint16x8_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<8 x !u16i>) -> !u16i

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_I:%.*]] = call i16 @llvm.vector.reduce.add.v8i16(<8 x i16> [[A]])
// LLVM-NEXT:    ret i16 [[VADDVQ_I]]
  return vaddvq_u16(a);
}

// LLVM-LABEL: @test_vaddv_u32(
// CIR-LABEL: @vaddv_u32(
uint32_t test_vaddv_u32(uint32x2_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<2 x !u32i>) -> !u32i

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VADDV_I:%.*]] = call i32 @llvm.vector.reduce.add.v2i32(<2 x i32> [[A]])
// LLVM-NEXT:    ret i32 [[VADDV_I]]
  return vaddv_u32(a);
}

// LLVM-LABEL: @test_vaddvq_u32(
// CIR-LABEL: @vaddvq_u32(
uint32_t test_vaddvq_u32(uint32x4_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<4 x !u32i>) -> !u32i

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_I:%.*]] = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> [[A]])
// LLVM-NEXT:    ret i32 [[VADDVQ_I]]
  return vaddvq_u32(a);
}

// LLVM-LABEL: @test_vaddvq_u64(
// CIR-LABEL: @vaddvq_u64(
uint64_t test_vaddvq_u64(uint64x2_t a) {
// CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<2 x !u64i>) -> !u64i

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_I:%.*]] = call i64 @llvm.vector.reduce.add.v2i64(<2 x i64> [[A]])
// LLVM-NEXT:    ret i64 [[VADDVQ_I]]
  return vaddvq_u64(a);
}

// LLVM-LABEL: @test_vaddv_f32(
// CIR-LABEL: @vaddv_f32(
float32_t test_vaddv_f32(float32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.faddv" %{{.*}} : (!cir.vector<2 x !cir.float>) -> !cir.float

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VADDV_F32_I:%.*]] = call float @llvm.aarch64.neon.faddv.f32.v2f32(<2 x float> [[A]])
// LLVM-NEXT:    ret float [[VADDV_F32_I]]
  return vaddv_f32(a);
}

// LLVM-LABEL: @test_vaddvq_f32(
// CIR-LABEL: @vaddvq_f32(
float32_t test_vaddvq_f32(float32x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.faddv" %{{.*}} : (!cir.vector<4 x !cir.float>) -> !cir.float

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_F32_I:%.*]] = call float @llvm.aarch64.neon.faddv.f32.v4f32(<4 x float> [[A]])
// LLVM-NEXT:    ret float [[VADDVQ_F32_I]]
  return vaddvq_f32(a);
}

// LLVM-LABEL: @test_vaddvq_f64(
// CIR-LABEL: @vaddvq_f64(
float64_t test_vaddvq_f64(float64x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.faddv" %{{.*}} : (!cir.vector<2 x !cir.double>) -> !cir.double

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[VADDVQ_F64_I:%.*]] = call double @llvm.aarch64.neon.faddv.f64.v2f64(<2 x double> [[A]])
// LLVM-NEXT:    ret double [[VADDVQ_F64_I]]
  return vaddvq_f64(a);
}

//===----------------------------------------------------------------------===//
// 2.1.1.13.2 Addition across vector widening
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#addition-across-vector-widening
//===----------------------------------------------------------------------===//

// LLVM-LABEL: @test_vaddlv_s8(
// CIR-LABEL: @vaddlv_s8(
int16_t test_vaddlv_s8(int8x8_t a) {
// CIR: [[VADDLV_I:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.saddlv" %{{.*}} : (!cir.vector<8 x !s8i>) -> !s32i
// CIR: cir.cast integral [[VADDLV_I]] : !s32i -> !s16i

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_I:%.*]] = call i32 @llvm.aarch64.neon.saddlv.i32.v8i8(<8 x i8> [[A]])
// LLVM-NEXT:    [[TMP0:%.*]] = trunc i32 [[VADDLV_I]] to i16
// LLVM-NEXT:    ret i16 [[TMP0]]
  return vaddlv_s8(a);
}

// LLVM-LABEL: @test_vaddlv_s16(
// CIR-LABEL: @vaddlv_s16(
int32_t test_vaddlv_s16(int16x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.saddlv" %{{.*}} : (!cir.vector<4 x !s16i>) -> !s32i

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_I:%.*]] = call i32 @llvm.aarch64.neon.saddlv.i32.v4i16(<4 x i16> [[A]])
// LLVM-NEXT:    ret i32 [[VADDLV_I]]
  return vaddlv_s16(a);
}

// LLVM-LABEL: @test_vaddlv_s32(
// CIR-LABEL: @vaddlv_s32(
int64_t test_vaddlv_s32(int32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.saddlv" %{{.*}} : (!cir.vector<2 x !s32i>) -> !s64i

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_S32_I:%.*]] = call i64 @llvm.aarch64.neon.saddlv.i64.v2i32(<2 x i32> [[A]])
// LLVM-NEXT:    ret i64 [[VADDLV_S32_I]]
  return vaddlv_s32(a);
}

// LLVM-LABEL: @test_vaddlv_u8(
// CIR-LABEL: @vaddlv_u8(
uint16_t test_vaddlv_u8(uint8x8_t a) {
// CIR: [[VADDLV_I:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.uaddlv" %{{.*}} : (!cir.vector<8 x !u8i>) -> !u32i
// CIR: cir.cast integral [[VADDLV_I]] : !u32i -> !u16i

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_I:%.*]] = call i32 @llvm.aarch64.neon.uaddlv.i32.v8i8(<8 x i8> [[A]])
// LLVM-NEXT:    [[TMP0:%.*]] = trunc i32 [[VADDLV_I]] to i16
// LLVM-NEXT:    ret i16 [[TMP0]]
  return vaddlv_u8(a);
}

// LLVM-LABEL: @test_vaddlv_u16(
// CIR-LABEL: @vaddlv_u16(
uint32_t test_vaddlv_u16(uint16x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uaddlv" %{{.*}} : (!cir.vector<4 x !u16i>) -> !u32i

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_I:%.*]] = call i32 @llvm.aarch64.neon.uaddlv.i32.v4i16(<4 x i16> [[A]])
// LLVM-NEXT:    ret i32 [[VADDLV_I]]
  return vaddlv_u16(a);
}

// LLVM-LABEL: @test_vaddlv_u32(
// CIR-LABEL: @vaddlv_u32(
uint64_t test_vaddlv_u32(uint32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uaddlv" %{{.*}} : (!cir.vector<2 x !u32i>) -> !u64i

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_U32_I:%.*]] = call i64 @llvm.aarch64.neon.uaddlv.i64.v2i32(<2 x i32> [[A]])
// LLVM-NEXT:    ret i64 [[VADDLV_U32_I]]
  return vaddlv_u32(a);
}

// LLVM-LABEL: @test_vaddlvq_s8(
// CIR-LABEL: @vaddlvq_s8(
int16_t test_vaddlvq_s8(int8x16_t a) {
// CIR: [[VADDLV_I:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.saddlv" %{{.*}} : (!cir.vector<16 x !s8i>) -> !s32i
// CIR: cir.cast integral [[VADDLV_I]] : !s32i -> !s16i

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_I:%.*]] = call i32 @llvm.aarch64.neon.saddlv.i32.v16i8(<16 x i8> [[A]])
// LLVM-NEXT:    [[TMP0:%.*]] = trunc i32 [[VADDLV_I]] to i16
// LLVM-NEXT:    ret i16 [[TMP0]]
  return vaddlvq_s8(a);
}

// LLVM-LABEL: @test_vaddlvq_s16(
// CIR-LABEL: @vaddlvq_s16(
int32_t test_vaddlvq_s16(int16x8_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.saddlv" %{{.*}} : (!cir.vector<8 x !s16i>) -> !s32i

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_I:%.*]] = call i32 @llvm.aarch64.neon.saddlv.i32.v8i16(<8 x i16> [[A]])
// LLVM-NEXT:    ret i32 [[VADDLV_I]]
  return vaddlvq_s16(a);
}

// LLVM-LABEL: @test_vaddlvq_s32(
// CIR-LABEL: @vaddlvq_s32(
int64_t test_vaddlvq_s32(int32x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.saddlv" %{{.*}} : (!cir.vector<4 x !s32i>) -> !s64i

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLVQ_S32_I:%.*]] = call i64 @llvm.aarch64.neon.saddlv.i64.v4i32(<4 x i32> [[A]])
// LLVM-NEXT:    ret i64 [[VADDLVQ_S32_I]]
  return vaddlvq_s32(a);
}

// LLVM-LABEL: @test_vaddlvq_u8(
// CIR-LABEL: @vaddlvq_u8(
uint16_t test_vaddlvq_u8(uint8x16_t a) {
// CIR: [[VADDLV_I:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.uaddlv" %{{.*}} : (!cir.vector<16 x !u8i>) -> !u32i
// CIR: cir.cast integral [[VADDLV_I]] : !u32i -> !u16i

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_I:%.*]] = call i32 @llvm.aarch64.neon.uaddlv.i32.v16i8(<16 x i8> [[A]])
// LLVM-NEXT:    [[TMP0:%.*]] = trunc i32 [[VADDLV_I]] to i16
// LLVM-NEXT:    ret i16 [[TMP0]]
  return vaddlvq_u8(a);
}

// LLVM-LABEL: @test_vaddlvq_u16(
// CIR-LABEL: @vaddlvq_u16(
uint32_t test_vaddlvq_u16(uint16x8_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uaddlv" %{{.*}} : (!cir.vector<8 x !u16i>) -> !u32i

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLV_I:%.*]] = call i32 @llvm.aarch64.neon.uaddlv.i32.v8i16(<8 x i16> [[A]])
// LLVM-NEXT:    ret i32 [[VADDLV_I]]
  return vaddlvq_u16(a);
}

// LLVM-LABEL: @test_vaddlvq_u32(
// CIR-LABEL: @vaddlvq_u32(
uint64_t test_vaddlvq_u32(uint32x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.uaddlv" %{{.*}} : (!cir.vector<4 x !u32i>) -> !u64i

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM:    [[VADDLVQ_U32_I:%.*]] = call i64 @llvm.aarch64.neon.uaddlv.i64.v4i32(<4 x i32> [[A]])
// LLVM-NEXT:    ret i64 [[VADDLVQ_U32_I]]
  return vaddlvq_u32(a);
}

//===------------------------------------------------------===//
// 2.1.3.1.6.  Vector shift left and insert
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-shift-left-and-insert
//===------------------------------------------------------===//

// ALL-LABEL: @test_vsli_n_s8(
int8x8_t test_vsli_n_s8(int8x8_t a, int8x8_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>, !s32i) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM: [[VSLI:%.*]] = call <8 x i8> @llvm.aarch64.neon.vsli.v8i8(<8 x i8> [[A]], <8 x i8> [[B]], i32 3)
// LLVM: ret <8 x i8> [[VSLI]]
  return vsli_n_s8(a, b, 3);
}

// ALL-LABEL: @test_vsliq_n_s8(
int8x16_t test_vsliq_n_s8(int8x16_t a, int8x16_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !s32i) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM: [[VSLI:%.*]] = call <16 x i8> @llvm.aarch64.neon.vsli.v16i8(<16 x i8> [[A]], <16 x i8> [[B]], i32 3)
// LLVM: ret <16 x i8> [[VSLI]]
  return vsliq_n_s8(a, b, 3);
}

// ALL-LABEL: @test_vsli_n_s16(
int16x4_t test_vsli_n_s16(int16x4_t a, int16x4_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM: [[VSLI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM: [[VSLI:%.*]] = call <4 x i16> @llvm.aarch64.neon.vsli.v4i16(<4 x i16> [[VSLI_N]], <4 x i16> [[VSLI_N1]], i32 3)
// LLVM: ret <4 x i16> [[VSLI]]
  return vsli_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vsliq_n_s16(
int16x8_t test_vsliq_n_s16(int16x8_t a, int16x8_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VSLI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM: [[VSLI:%.*]] = call <8 x i16> @llvm.aarch64.neon.vsli.v8i16(<8 x i16> [[VSLI_N]], <8 x i16> [[VSLI_N1]], i32 3)
// LLVM: ret <8 x i16> [[VSLI]]
  return vsliq_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vsli_n_s32(
int32x2_t test_vsli_n_s32(int32x2_t a, int32x2_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>, !s32i) -> !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM: [[VSLI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM: [[VSLI:%.*]] = call <2 x i32> @llvm.aarch64.neon.vsli.v2i32(<2 x i32> [[VSLI_N]], <2 x i32> [[VSLI_N1]], i32 3)
// LLVM: ret <2 x i32> [[VSLI]]
  return vsli_n_s32(a, b, 3);
}

// ALL-LABEL: @test_vsliq_n_s32(
int32x4_t test_vsliq_n_s32(int32x4_t a, int32x4_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>, !s32i) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM: [[VSLI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM: [[VSLI:%.*]] = call <4 x i32> @llvm.aarch64.neon.vsli.v4i32(<4 x i32> [[VSLI_N]], <4 x i32> [[VSLI_N1]], i32 3)
// LLVM: ret <4 x i32> [[VSLI]]
  return vsliq_n_s32(a, b, 3);
}

// ALL-LABEL: @test_vsli_n_s64(
int64x1_t test_vsli_n_s64(int64x1_t a, int64x1_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>, !s32i) -> !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VSLI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM: [[VSLI:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsli.v1i64(<1 x i64> [[VSLI_N]], <1 x i64> [[VSLI_N1]], i32 1)
// LLVM: ret <1 x i64> [[VSLI]]
  return vsli_n_s64(a, b, 1);
}

// ALL-LABEL: @test_vsliq_n_s64(
int64x2_t test_vsliq_n_s64(int64x2_t a, int64x2_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>, !s32i) -> !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VSLI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM: [[VSLI:%.*]] = call <2 x i64> @llvm.aarch64.neon.vsli.v2i64(<2 x i64> [[VSLI_N]], <2 x i64> [[VSLI_N1]], i32 3)
// LLVM: ret <2 x i64> [[VSLI]]
  return vsliq_n_s64(a, b, 3);
}

// ALL-LABEL: @test_vsli_n_u8(
uint8x8_t test_vsli_n_u8(uint8x8_t a, uint8x8_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>, !s32i) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM: [[VSLI:%.*]] = call <8 x i8> @llvm.aarch64.neon.vsli.v8i8(<8 x i8> [[A]], <8 x i8> [[B]], i32 3)
// LLVM: ret <8 x i8> [[VSLI]]
  return vsli_n_u8(a, b, 3);
}

// ALL-LABEL: @test_vsliq_n_u8(
uint8x16_t test_vsliq_n_u8(uint8x16_t a, uint8x16_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>, !s32i) -> !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM: [[VSLI:%.*]] = call <16 x i8> @llvm.aarch64.neon.vsli.v16i8(<16 x i8> [[A]], <16 x i8> [[B]], i32 3)
// LLVM: ret <16 x i8> [[VSLI]]
  return vsliq_n_u8(a, b, 3);
}

// ALL-LABEL: @test_vsli_n_u16(
uint16x4_t test_vsli_n_u16(uint16x4_t a, uint16x4_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>, !s32i) -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM: [[VSLI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM: [[VSLI:%.*]] = call <4 x i16> @llvm.aarch64.neon.vsli.v4i16(<4 x i16> [[VSLI_N]], <4 x i16> [[VSLI_N1]], i32 3)
// LLVM: ret <4 x i16> [[VSLI]]
  return vsli_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vsliq_n_u16(
uint16x8_t test_vsliq_n_u16(uint16x8_t a, uint16x8_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>, !s32i) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VSLI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM: [[VSLI:%.*]] = call <8 x i16> @llvm.aarch64.neon.vsli.v8i16(<8 x i16> [[VSLI_N]], <8 x i16> [[VSLI_N1]], i32 3)
// LLVM: ret <8 x i16> [[VSLI]]
  return vsliq_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vsli_n_u32(
uint32x2_t test_vsli_n_u32(uint32x2_t a, uint32x2_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>, !s32i) -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM: [[VSLI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM: [[VSLI:%.*]] = call <2 x i32> @llvm.aarch64.neon.vsli.v2i32(<2 x i32> [[VSLI_N]], <2 x i32> [[VSLI_N1]], i32 3)
// LLVM: ret <2 x i32> [[VSLI]]
  return vsli_n_u32(a, b, 3);
}

// ALL-LABEL: @test_vsliq_n_u32(
uint32x4_t test_vsliq_n_u32(uint32x4_t a, uint32x4_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>, !s32i) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM: [[VSLI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM: [[VSLI:%.*]] = call <4 x i32> @llvm.aarch64.neon.vsli.v4i32(<4 x i32> [[VSLI_N]], <4 x i32> [[VSLI_N1]], i32 3)
// LLVM: ret <4 x i32> [[VSLI]]
  return vsliq_n_u32(a, b, 3);
}

// ALL-LABEL: @test_vsli_n_u64(
uint64x1_t test_vsli_n_u64(uint64x1_t a, uint64x1_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<1 x !u64i>, !cir.vector<1 x !u64i>, !s32i) -> !cir.vector<1 x !u64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VSLI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM: [[VSLI:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsli.v1i64(<1 x i64> [[VSLI_N]], <1 x i64> [[VSLI_N1]], i32 1)
// LLVM: ret <1 x i64> [[VSLI]]
  return vsli_n_u64(a, b, 1);
}

// ALL-LABEL: @test_vsliq_n_u64(
uint64x2_t test_vsliq_n_u64(uint64x2_t a, uint64x2_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !u64i>, !cir.vector<2 x !u64i>, !s32i) -> !cir.vector<2 x !u64i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VSLI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM: [[VSLI:%.*]] = call <2 x i64> @llvm.aarch64.neon.vsli.v2i64(<2 x i64> [[VSLI_N]], <2 x i64> [[VSLI_N1]], i32 3)
// LLVM: ret <2 x i64> [[VSLI]]
  return vsliq_n_u64(a, b, 3);
}

// ALL-LABEL: @test_vsli_n_p64(
poly64x1_t test_vsli_n_p64(poly64x1_t a, poly64x1_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>, !s32i) -> !cir.vector<1 x !s64i>

// LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM: [[VSLI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM: [[VSLI:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsli.v1i64(<1 x i64> [[VSLI_N]], <1 x i64> [[VSLI_N1]], i32 0)
// LLVM: ret <1 x i64> [[VSLI]]
  return vsli_n_p64(a, b, 0);
}

// ALL-LABEL: @test_vsliq_n_p64(
poly64x2_t test_vsliq_n_p64(poly64x2_t a, poly64x2_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>, !s32i) -> !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM: [[VSLI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM: [[VSLI:%.*]] = call <2 x i64> @llvm.aarch64.neon.vsli.v2i64(<2 x i64> [[VSLI_N]], <2 x i64> [[VSLI_N1]], i32 0)
// LLVM: ret <2 x i64> [[VSLI]]
  return vsliq_n_p64(a, b, 0);
}

// ALL-LABEL: @test_vsli_n_p8(
poly8x8_t test_vsli_n_p8(poly8x8_t a, poly8x8_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>, !s32i) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM: [[VSLI:%.*]] = call <8 x i8> @llvm.aarch64.neon.vsli.v8i8(<8 x i8> [[A]], <8 x i8> [[B]], i32 3)
// LLVM: ret <8 x i8> [[VSLI]]
  return vsli_n_p8(a, b, 3);
}

// ALL-LABEL: @test_vsliq_n_p8(
poly8x16_t test_vsliq_n_p8(poly8x16_t a, poly8x16_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !s32i) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM: [[VSLI:%.*]] = call <16 x i8> @llvm.aarch64.neon.vsli.v16i8(<16 x i8> [[A]], <16 x i8> [[B]], i32 3)
// LLVM: ret <16 x i8> [[VSLI]]
  return vsliq_n_p8(a, b, 3);
}

// ALL-LABEL: @test_vsli_n_p16(
poly16x4_t test_vsli_n_p16(poly16x4_t a, poly16x4_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM: [[VSLI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM: [[VSLI:%.*]] = call <4 x i16> @llvm.aarch64.neon.vsli.v4i16(<4 x i16> [[VSLI_N]], <4 x i16> [[VSLI_N1]], i32 15)
// LLVM: ret <4 x i16> [[VSLI]]
  return vsli_n_p16(a, b, 15);
}

// ALL-LABEL: @test_vsliq_n_p16(
poly16x8_t test_vsliq_n_p16(poly16x8_t a, poly16x8_t b) {
// CIR: [[VSLI:%.*]] = cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM: [[VSLI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM: [[VSLI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM: [[VSLI:%.*]] = call <8 x i16> @llvm.aarch64.neon.vsli.v8i16(<8 x i16> [[VSLI_N]], <8 x i16> [[VSLI_N1]], i32 15)
// LLVM: ret <8 x i16> [[VSLI]]
  return vsliq_n_p16(a, b, 15);
}

//===------------------------------------------------------===//
// 2.1.3.2.9 Vector Shift Right and Insert
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-shift-right-and-insert
//===------------------------------------------------------===//

// ALL-LABEL: @test_vsri_n_s8(
int8x8_t test_vsri_n_s8(int8x8_t a, int8x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]], <8 x i8> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[VSRI_N:%.*]] = call <8 x i8> @llvm.aarch64.neon.vsri.v8i8(<8 x i8> [[A]], <8 x i8> [[B]], i32 3)
// LLVM:    ret <8 x i8> [[VSRI_N]]
  return vsri_n_s8(a, b, 3);
}

// ALL-LABEL: @test_vsri_n_s16(
int16x4_t test_vsri_n_s16(int16x4_t a, int16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]], <4 x i16> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <4 x i16> @llvm.aarch64.neon.vsri.v4i16(<4 x i16> [[VSRI_N]], <4 x i16> [[VSRI_N1]], i32 3)
// LLVM:    ret <4 x i16> [[VSRI_N2]]
  return vsri_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vsri_n_s32(
int32x2_t test_vsri_n_s32(int32x2_t a, int32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]], <2 x i32> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <2 x i32> @llvm.aarch64.neon.vsri.v2i32(<2 x i32> [[VSRI_N]], <2 x i32> [[VSRI_N1]], i32 3)
// LLVM:    ret <2 x i32> [[VSRI_N2]]
  return vsri_n_s32(a, b, 3);
}

// ALL-LABEL: @test_vsriq_n_s8(
int8x16_t test_vsriq_n_s8(int8x16_t a, int8x16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]], <16 x i8> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[VSRI_N:%.*]] = call <16 x i8> @llvm.aarch64.neon.vsri.v16i8(<16 x i8> [[A]], <16 x i8> [[B]], i32 3)
// LLVM:    ret <16 x i8> [[VSRI_N]]
  return vsriq_n_s8(a, b, 3);
}

// ALL-LABEL: @test_vsriq_n_s16(
int16x8_t test_vsriq_n_s16(int16x8_t a, int16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]], <8 x i16> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <8 x i16> @llvm.aarch64.neon.vsri.v8i16(<8 x i16> [[VSRI_N]], <8 x i16> [[VSRI_N1]], i32 3)
// LLVM:    ret <8 x i16> [[VSRI_N2]]
  return vsriq_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vsriq_n_s32(
int32x4_t test_vsriq_n_s32(int32x4_t a, int32x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]], <4 x i32> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <4 x i32> @llvm.aarch64.neon.vsri.v4i32(<4 x i32> [[VSRI_N]], <4 x i32> [[VSRI_N1]], i32 3)
// LLVM:    ret <4 x i32> [[VSRI_N2]]
  return vsriq_n_s32(a, b, 3);
}

// ALL-LABEL: @test_vsriq_n_s64(
int64x2_t test_vsriq_n_s64(int64x2_t a, int64x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]], <2 x i64> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <2 x i64> @llvm.aarch64.neon.vsri.v2i64(<2 x i64> [[VSRI_N]], <2 x i64> [[VSRI_N1]], i32 3)
// LLVM:    ret <2 x i64> [[VSRI_N2]]
  return vsriq_n_s64(a, b, 3);
}

// ALL-LABEL: @test_vsri_n_u8(
uint8x8_t test_vsri_n_u8(uint8x8_t a, uint8x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]], <8 x i8> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[VSRI_N:%.*]] = call <8 x i8> @llvm.aarch64.neon.vsri.v8i8(<8 x i8> [[A]], <8 x i8> [[B]], i32 3)
// LLVM:    ret <8 x i8> [[VSRI_N]]
  return vsri_n_u8(a, b, 3);
}

// ALL-LABEL: @test_vsri_n_u16(
uint16x4_t test_vsri_n_u16(uint16x4_t a, uint16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]], <4 x i16> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <4 x i16> @llvm.aarch64.neon.vsri.v4i16(<4 x i16> [[VSRI_N]], <4 x i16> [[VSRI_N1]], i32 3)
// LLVM:    ret <4 x i16> [[VSRI_N2]]
  return vsri_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vsri_n_u32(
uint32x2_t test_vsri_n_u32(uint32x2_t a, uint32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <2 x i32> {{.*}}[[A:%.*]], <2 x i32> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <2 x i32> @llvm.aarch64.neon.vsri.v2i32(<2 x i32> [[VSRI_N]], <2 x i32> [[VSRI_N1]], i32 3)
// LLVM:    ret <2 x i32> [[VSRI_N2]]
  return vsri_n_u32(a, b, 3);
}

// ALL-LABEL: @test_vsriq_n_u8(
uint8x16_t test_vsriq_n_u8(uint8x16_t a, uint8x16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]], <16 x i8> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[VSRI_N:%.*]] = call <16 x i8> @llvm.aarch64.neon.vsri.v16i8(<16 x i8> [[A]], <16 x i8> [[B]], i32 3)
// LLVM:    ret <16 x i8> [[VSRI_N]]
  return vsriq_n_u8(a, b, 3);
}

// ALL-LABEL: @test_vsriq_n_u16(
uint16x8_t test_vsriq_n_u16(uint16x8_t a, uint16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]], <8 x i16> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <8 x i16> @llvm.aarch64.neon.vsri.v8i16(<8 x i16> [[VSRI_N]], <8 x i16> [[VSRI_N1]], i32 3)
// LLVM:    ret <8 x i16> [[VSRI_N2]]
  return vsriq_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vsriq_n_u32(
uint32x4_t test_vsriq_n_u32(uint32x4_t a, uint32x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <4 x i32> {{.*}}[[A:%.*]], <4 x i32> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <4 x i32> @llvm.aarch64.neon.vsri.v4i32(<4 x i32> [[VSRI_N]], <4 x i32> [[VSRI_N1]], i32 3)
// LLVM:    ret <4 x i32> [[VSRI_N2]]
  return vsriq_n_u32(a, b, 3);
}

// ALL-LABEL: @test_vsriq_n_u64(
uint64x2_t test_vsriq_n_u64(uint64x2_t a, uint64x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]], <2 x i64> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <2 x i64> @llvm.aarch64.neon.vsri.v2i64(<2 x i64> [[VSRI_N]], <2 x i64> [[VSRI_N1]], i32 3)
// LLVM:    ret <2 x i64> [[VSRI_N2]]
  return vsriq_n_u64(a, b, 3);
}

// ALL-LABEL: @test_vsri_n_p8(
poly8x8_t test_vsri_n_p8(poly8x8_t a, poly8x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <8 x i8> {{.*}}[[A:%.*]], <8 x i8> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[VSRI_N:%.*]] = call <8 x i8> @llvm.aarch64.neon.vsri.v8i8(<8 x i8> [[A]], <8 x i8> [[B]], i32 3)
// LLVM:    ret <8 x i8> [[VSRI_N]]
  return vsri_n_p8(a, b, 3);
}

// ALL-LABEL: @test_vsri_n_p16(
poly16x4_t test_vsri_n_p16(poly16x4_t a, poly16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <4 x i16> {{.*}}[[A:%.*]], <4 x i16> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <4 x i16> @llvm.aarch64.neon.vsri.v4i16(<4 x i16> [[VSRI_N]], <4 x i16> [[VSRI_N1]], i32 15)
// LLVM:    ret <4 x i16> [[VSRI_N2]]
  return vsri_n_p16(a, b, 15);
}

// ALL-LABEL: @test_vsriq_n_p8(
poly8x16_t test_vsriq_n_p8(poly8x16_t a, poly8x16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <16 x i8> {{.*}}[[A:%.*]], <16 x i8> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[VSRI_N:%.*]] = call <16 x i8> @llvm.aarch64.neon.vsri.v16i8(<16 x i8> [[A]], <16 x i8> [[B]], i32 3)
// LLVM:    ret <16 x i8> [[VSRI_N]]
  return vsriq_n_p8(a, b, 3);
}

// ALL-LABEL: @test_vsriq_n_p16(
poly16x8_t test_vsriq_n_p16(poly16x8_t a, poly16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <8 x i16> {{.*}}[[A:%.*]], <8 x i16> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <8 x i16> @llvm.aarch64.neon.vsri.v8i16(<8 x i16> [[VSRI_N]], <8 x i16> [[VSRI_N1]], i32 15)
// LLVM:    ret <8 x i16> [[VSRI_N2]]
  return vsriq_n_p16(a, b, 15);
}

// ALL-LABEL: @test_vsrid_n_s64(
int64_t test_vsrid_n_s64(int64_t a, int64_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: i64 {{.*}}[[A:%.*]], i64 {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[T0:%.*]] = bitcast i64 [[A]] to <1 x i64>
// LLVM-NEXT:    [[T1:%.*]] = bitcast i64 [[B]] to <1 x i64>
// LLVM-NEXT:    [[T2:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsri.v1i64(<1 x i64> [[T0]], <1 x i64> [[T1]], i32 63)
// LLVM-NEXT:    [[T3:%.*]] = bitcast <1 x i64> [[T2]] to i64
// LLVM:    ret i64 [[T3]]
  return (int64_t)vsrid_n_s64(a, b, 63);
}

// ALL-LABEL: @test_vsri_n_s64(
int64x1_t test_vsri_n_s64(int64x1_t a, int64x1_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]], <1 x i64> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsri.v1i64(<1 x i64> [[VSRI_N]], <1 x i64> [[VSRI_N1]], i32 1)
// LLVM:    ret <1 x i64> [[VSRI_N2]]
  return vsri_n_s64(a, b, 1);
}

// ALL-LABEL: @test_vsrid_n_u64(
uint64_t test_vsrid_n_u64(uint64_t a, uint64_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: i64 {{.*}}[[A:%.*]], i64 {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[T0:%.*]] = bitcast i64 [[A]] to <1 x i64>
// LLVM-NEXT:    [[T1:%.*]] = bitcast i64 [[B]] to <1 x i64>
// LLVM-NEXT:    [[T2:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsri.v1i64(<1 x i64> [[T0]], <1 x i64> [[T1]], i32 63)
// LLVM-NEXT:    [[T3:%.*]] = bitcast <1 x i64> [[T2]] to i64
// LLVM:    ret i64 [[T3]]
  return (uint64_t)vsrid_n_u64(a, b, 63);
}

// ALL-LABEL: @test_vsri_n_u64(
uint64x1_t test_vsri_n_u64(uint64x1_t a, uint64x1_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]], <1 x i64> {{.*}}[[B:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsri.v1i64(<1 x i64> [[VSRI_N]], <1 x i64> [[VSRI_N1]], i32 1)
// LLVM:    ret <1 x i64> [[VSRI_N2]]
  return vsri_n_u64(a, b, 1);
}

// ALL-LABEL: @test_vsri_n_p64(
poly64x1_t test_vsri_n_p64(poly64x1_t a, poly64x1_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <1 x i64> {{.*}}[[A:%.*]], <1 x i64> {{.*}}[[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsri.v1i64(<1 x i64> [[VSRI_N]], <1 x i64> [[VSRI_N1]], i32 33)
// LLVM:    ret <1 x i64> [[VSRI_N2]]
  return vsri_n_p64(a, b, 33);
}

// ALL-LABEL: @test_vsriq_n_p64(
poly64x2_t test_vsriq_n_p64(poly64x2_t a, poly64x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsri"

// LLVM-SAME: <2 x i64> {{.*}}[[A:%.*]], <2 x i64> {{.*}}[[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VSRI_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
// LLVM-NEXT:    [[VSRI_N1:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
// LLVM-NEXT:    [[VSRI_N2:%.*]] = call <2 x i64> @llvm.aarch64.neon.vsri.v2i64(<2 x i64> [[VSRI_N]], <2 x i64> [[VSRI_N1]], i32 64)
// LLVM:    ret <2 x i64> [[VSRI_N2]]
  return vsriq_n_p64(a, b, 64);
}

//===------------------------------------------------------===//
// 2.1.3.1.6.  Vector shift left and insert (scalar)
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-shift-left-and-insert
//===------------------------------------------------------===//

// ALL-LABEL: @test_vslid_n_s64(
int64_t test_vslid_n_s64(int64_t a, int64_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>, !s32i) -> !cir.vector<1 x !s64i>

// LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast i64 [[A]] to <1 x i64>
// LLVM: [[TMP1:%.*]] = bitcast i64 [[B]] to <1 x i64>
// LLVM: [[VSLID:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsli.v1i64(<1 x i64> [[TMP0]], <1 x i64> [[TMP1]], i32 63)
// LLVM: [[RET:%.*]] = bitcast <1 x i64> [[VSLID]] to i64
// LLVM: ret i64 [[RET]]
  return (int64_t)vslid_n_s64(a, b, 63);
}

// ALL-LABEL: @test_vslid_n_u64(
uint64_t test_vslid_n_u64(uint64_t a, uint64_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.vsli" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<1 x !u64i>, !cir.vector<1 x !u64i>, !s32i) -> !cir.vector<1 x !u64i>

// LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]])
// LLVM: [[TMP0:%.*]] = bitcast i64 [[A]] to <1 x i64>
// LLVM: [[TMP1:%.*]] = bitcast i64 [[B]] to <1 x i64>
// LLVM: [[VSLID:%.*]] = call <1 x i64> @llvm.aarch64.neon.vsli.v1i64(<1 x i64> [[TMP0]], <1 x i64> [[TMP1]], i32 63)
// LLVM: [[RET:%.*]] = bitcast <1 x i64> [[VSLID]] to i64
// LLVM: ret i64 [[RET]]
  return (uint64_t)vslid_n_u64(a, b, 63);
}

//===----------------------------------------------------------------------===//
// 2.1.1.12.3. Pairwise maximum
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#pairwise-maximum
//===----------------------------------------------------------------------===//

// LLVM-LABEL: @test_vpmax_s8(
// CIR-LABEL: @vpmax_s8(
int8x8_t test_vpmax_s8(int8x8_t a, int8x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.smaxp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VPMAX_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.smaxp.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM-NEXT:    ret <8 x i8> [[VPMAX_I]]
  return vpmax_s8(a, b);
}

// LLVM-LABEL: @test_vpmax_s16(
// CIR-LABEL: @vpmax_s16(
int16x4_t test_vpmax_s16(int16x4_t a, int16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.smaxp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.smaxp.v4i16(<4 x i16> [[VPMAX_I]], <4 x i16> [[VPMAX1_I]])
// LLVM-NEXT:    ret <4 x i16> [[VPMAX2_I]]
  return vpmax_s16(a, b);
}

// LLVM-LABEL: @test_vpmax_s32(
// CIR-LABEL: @vpmax_s32(
int32x2_t test_vpmax_s32(int32x2_t a, int32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.smaxp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.smaxp.v2i32(<2 x i32> [[VPMAX_I]], <2 x i32> [[VPMAX1_I]])
// LLVM-NEXT:    ret <2 x i32> [[VPMAX2_I]]
  return vpmax_s32(a, b);
}

// LLVM-LABEL: @test_vpmax_u8(
// CIR-LABEL: @vpmax_u8(
uint8x8_t test_vpmax_u8(uint8x8_t a, uint8x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.umaxp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VPMAX_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.umaxp.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
// LLVM-NEXT:    ret <8 x i8> [[VPMAX_I]]
  return vpmax_u8(a, b);
}

// LLVM-LABEL: @test_vpmax_u16(
// CIR-LABEL: @vpmax_u16(
uint16x4_t test_vpmax_u16(uint16x4_t a, uint16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.umaxp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.umaxp.v4i16(<4 x i16> [[VPMAX_I]], <4 x i16> [[VPMAX1_I]])
// LLVM-NEXT:    ret <4 x i16> [[VPMAX2_I]]
  return vpmax_u16(a, b);
}

// LLVM-LABEL: @test_vpmax_u32(
// CIR-LABEL: @vpmax_u32(
uint32x2_t test_vpmax_u32(uint32x2_t a, uint32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.umaxp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.umaxp.v2i32(<2 x i32> [[VPMAX_I]], <2 x i32> [[VPMAX1_I]])
// LLVM-NEXT:    ret <2 x i32> [[VPMAX2_I]]
  return vpmax_u32(a, b);
}

// LLVM-LABEL: @test_vpmax_f32(
// CIR-LABEL: @vpmax_f32(
float32x2_t test_vpmax_f32(float32x2_t a, float32x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]], <2 x float> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x float> [[B]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.fmaxp.v2f32(<2 x float> [[VPMAX_I]], <2 x float> [[VPMAX1_I]])
// LLVM-NEXT:    ret <2 x float> [[VPMAX2_I]]
  return vpmax_f32(a, b);
}

// LLVM-LABEL: @test_vpmaxq_s8(
// CIR-LABEL: @vpmaxq_s8(
int8x16_t test_vpmaxq_s8(int8x16_t a, int8x16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.smaxp" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VPMAX_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.smaxp.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
// LLVM-NEXT:    ret <16 x i8> [[VPMAX_I]]
  return vpmaxq_s8(a, b);
}

// LLVM-LABEL: @test_vpmaxq_s16(
// CIR-LABEL: @vpmaxq_s16(
int16x8_t test_vpmaxq_s16(int16x8_t a, int16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.smaxp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.smaxp.v8i16(<8 x i16> [[VPMAX_I]], <8 x i16> [[VPMAX1_I]])
// LLVM-NEXT:    ret <8 x i16> [[VPMAX2_I]]
  return vpmaxq_s16(a, b);
}

// LLVM-LABEL: @test_vpmaxq_s32(
// CIR-LABEL: @vpmaxq_s32(
int32x4_t test_vpmaxq_s32(int32x4_t a, int32x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.smaxp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.smaxp.v4i32(<4 x i32> [[VPMAX_I]], <4 x i32> [[VPMAX1_I]])
// LLVM-NEXT:    ret <4 x i32> [[VPMAX2_I]]
  return vpmaxq_s32(a, b);
}

// LLVM-LABEL: @test_vpmaxq_u8(
// CIR-LABEL: @vpmaxq_u8(
uint8x16_t test_vpmaxq_u8(uint8x16_t a, uint8x16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.umaxp" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
// LLVM:    [[VPMAX_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.umaxp.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
// LLVM-NEXT:    ret <16 x i8> [[VPMAX_I]]
  return vpmaxq_u8(a, b);
}

// LLVM-LABEL: @test_vpmaxq_u16(
// CIR-LABEL: @vpmaxq_u16(
uint16x8_t test_vpmaxq_u16(uint16x8_t a, uint16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.umaxp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.umaxp.v8i16(<8 x i16> [[VPMAX_I]], <8 x i16> [[VPMAX1_I]])
// LLVM-NEXT:    ret <8 x i16> [[VPMAX2_I]]
  return vpmaxq_u16(a, b);
}

// LLVM-LABEL: @test_vpmaxq_u32(
// CIR-LABEL: @vpmaxq_u32(
uint32x4_t test_vpmaxq_u32(uint32x4_t a, uint32x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.umaxp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.umaxp.v4i32(<4 x i32> [[VPMAX_I]], <4 x i32> [[VPMAX1_I]])
// LLVM-NEXT:    ret <4 x i32> [[VPMAX2_I]]
  return vpmaxq_u32(a, b);
}

// LLVM-LABEL: @test_vpmaxq_f32(
// CIR-LABEL: @vpmaxq_f32(
float32x4_t test_vpmaxq_f32(float32x4_t a, float32x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

// LLVM-SAME: <4 x float> {{.*}} [[A:%.*]], <4 x float> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <4 x float> [[B]] to <4 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.fmaxp.v4f32(<4 x float> [[VPMAX_I]], <4 x float> [[VPMAX1_I]])
// LLVM-NEXT:    ret <4 x float> [[VPMAX2_I]]
  return vpmaxq_f32(a, b);
}

// LLVM-LABEL: @test_vpmaxq_f64(
// CIR-LABEL: @vpmaxq_f64(
float64x2_t test_vpmaxq_f64(float64x2_t a, float64x2_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]], <2 x double> {{.*}} [[B:%.*]])
// LLVM:    [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <2 x double> [[B]] to <2 x i64>
// LLVM-NEXT:    [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
// LLVM-NEXT:    [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
// LLVM-NEXT:    [[VPMAX_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
// LLVM-NEXT:    [[VPMAX1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
// LLVM-NEXT:    [[VPMAX2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.fmaxp.v2f64(<2 x double> [[VPMAX_I]], <2 x double> [[VPMAX1_I]])
// LLVM-NEXT:    ret <2 x double> [[VPMAX2_I]]
  return vpmaxq_f64(a, b);
}

// LLVM-LABEL: @test_vpmaxs_f32(
// CIR-LABEL: @vpmaxs_f32(
float32_t test_vpmaxs_f32(float32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxv" %{{.*}} : (!cir.vector<2 x !cir.float>) -> !cir.float

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VPMAXS_F32_I:%.*]] = call float @llvm.aarch64.neon.fmaxv.f32.v2f32(<2 x float> [[A]])
// LLVM-NEXT:    ret float [[VPMAXS_F32_I]]
  return vpmaxs_f32(a);
}

// LLVM-LABEL: @test_vpmaxqd_f64(
// CIR-LABEL: @vpmaxqd_f64(
float64_t test_vpmaxqd_f64(float64x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxv" %{{.*}} : (!cir.vector<2 x !cir.double>) -> !cir.double

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[VPMAXQD_F64_I:%.*]] = call double @llvm.aarch64.neon.fmaxv.f64.v2f64(<2 x double> [[A]])
// LLVM-NEXT:    ret double [[VPMAXQD_F64_I]]
  return vpmaxqd_f64(a);
}

// LLVM-LABEL: @test_vpmaxnms_f32(
// CIR-LABEL: @vpmaxnms_f32(
float32_t test_vpmaxnms_f32(float32x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxnmv" %{{.*}} : (!cir.vector<2 x !cir.float>) -> !cir.float

// LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
// LLVM:    [[VPMAXNMS_F32_I:%.*]] = call float @llvm.aarch64.neon.fmaxnmv.f32.v2f32(<2 x float> [[A]])
// LLVM-NEXT:    ret float [[VPMAXNMS_F32_I]]
  return vpmaxnms_f32(a);
}

// LLVM-LABEL: @test_vpmaxnmqd_f64(
// CIR-LABEL: @vpmaxnmqd_f64(
float64_t test_vpmaxnmqd_f64(float64x2_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxnmv" %{{.*}} : (!cir.vector<2 x !cir.double>) -> !cir.double

// LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
// LLVM:    [[VPMAXNMQD_F64_I:%.*]] = call double @llvm.aarch64.neon.fmaxnmv.f64.v2f64(<2 x double> [[A]])
// LLVM-NEXT:    ret double [[VPMAXNMQD_F64_I]]
  return vpmaxnmqd_f64(a);
}

//===----------------------------------------------------------------------===//
// 2.1.3.1.5. Vector shift left and widen
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-shift-left-and-widen
//===----------------------------------------------------------------------===//

// ALL-LABEL: @test_vshll_n_s8(
int16x8_t test_vshll_n_s8(int8x8_t a) {
// CIR: cir.cast integral %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<8 x !s16i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<8 x !s16i>, %{{.*}} : !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = sext <8 x i8> [[A]] to <8 x i16>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <8 x i16> [[TMP0]], splat (i16 3)
// LLVM:    ret <8 x i16> [[VSHLL_N]]
  return vshll_n_s8(a, 3);
}

// ALL-LABEL: @test_vshll_n_s16(
int32x4_t test_vshll_n_s16(int16x4_t a) {
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<4 x !s16i> -> !cir.vector<4 x !s32i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<4 x !s32i>, %{{.*}} : !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[TMP2:%.*]] = sext <4 x i16> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <4 x i32> [[TMP2]], splat (i32 9)
// LLVM:    ret <4 x i32> [[VSHLL_N]]
  return vshll_n_s16(a, 9);
}

// ALL-LABEL: @test_vshll_n_s32(
int64x2_t test_vshll_n_s32(int32x2_t a) {
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<2 x !s32i> -> !cir.vector<2 x !s64i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<2 x !s64i>, %{{.*}} : !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = sext <2 x i32> [[TMP1]] to <2 x i64>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <2 x i64> [[TMP2]], splat (i64 19)
// LLVM:    ret <2 x i64> [[VSHLL_N]]
  return vshll_n_s32(a, 19);
}

// ALL-LABEL: @test_vshll_n_u8(
uint16x8_t test_vshll_n_u8(uint8x8_t a) {
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<8 x !u8i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<8 x !u8i> -> !cir.vector<8 x !u16i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<8 x !u16i>, %{{.*}} : !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = zext <8 x i8> [[A]] to <8 x i16>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <8 x i16> [[TMP0]], splat (i16 3)
// LLVM:    ret <8 x i16> [[VSHLL_N]]
  return vshll_n_u8(a, 3);
}

// ALL-LABEL: @test_vshll_n_u16(
uint32x4_t test_vshll_n_u16(uint16x4_t a) {
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !u16i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<4 x !u16i> -> !cir.vector<4 x !u32i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<4 x !u32i>, %{{.*}} : !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[TMP2:%.*]] = zext <4 x i16> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <4 x i32> [[TMP2]], splat (i32 9)
// LLVM:    ret <4 x i32> [[VSHLL_N]]
  return vshll_n_u16(a, 9);
}

// ALL-LABEL: @test_vshll_n_u32(
uint64x2_t test_vshll_n_u32(uint32x2_t a) {
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !u32i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<2 x !u32i> -> !cir.vector<2 x !u64i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<2 x !u64i>, %{{.*}} : !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

// LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = zext <2 x i32> [[TMP1]] to <2 x i64>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <2 x i64> [[TMP2]], splat (i64 19)
// LLVM:    ret <2 x i64> [[VSHLL_N]]
  return vshll_n_u32(a, 19);
}

// ALL-LABEL: @test_vshll_high_n_s8(
int16x8_t test_vshll_high_n_s8(int8x16_t a) {
// CIR: cir.call @vget_high_s8
// CIR: cir.cast integral %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<8 x !s16i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<8 x !s16i>, %{{.*}} : !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <16 x i8> [[A]], <16 x i8> [[A]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM-NEXT:    [[TMP0:%.*]] = sext <8 x i8> [[SHUFFLE_I]] to <8 x i16>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <8 x i16> [[TMP0]], splat (i16 3)
// LLVM:    ret <8 x i16> [[VSHLL_N]]
  return vshll_high_n_s8(a, 3);
}

// ALL-LABEL: @test_vshll_high_n_s16(
int32x4_t test_vshll_high_n_s16(int16x8_t a) {
// CIR: cir.call @vget_high_s16
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !s16i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<4 x !s16i> -> !cir.vector<4 x !s32i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<4 x !s32i>, %{{.*}} : !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <8 x i16> [[A]], <8 x i16> [[A]], <4 x i32> <i32 4, i32 5, i32 6, i32 7>
// LLVM-NEXT:    [[TMP0:%.*]] = bitcast <4 x i16> [[SHUFFLE_I]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[TMP2:%.*]] = sext <4 x i16> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <4 x i32> [[TMP2]], splat (i32 9)
// LLVM:    ret <4 x i32> [[VSHLL_N]]
  return vshll_high_n_s16(a, 9);
}

// ALL-LABEL: @test_vshll_high_n_s32(
int64x2_t test_vshll_high_n_s32(int32x4_t a) {
// CIR: cir.call @vget_high_s32
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !s32i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<2 x !s32i> -> !cir.vector<2 x !s64i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<2 x !s64i>, %{{.*}} : !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <4 x i32> [[A]], <4 x i32> [[A]], <2 x i32> <i32 2, i32 3>
// LLVM-NEXT:    [[TMP0:%.*]] = bitcast <2 x i32> [[SHUFFLE_I]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = sext <2 x i32> [[TMP1]] to <2 x i64>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <2 x i64> [[TMP2]], splat (i64 19)
// LLVM:    ret <2 x i64> [[VSHLL_N]]
  return vshll_high_n_s32(a, 19);
}

// ALL-LABEL: @test_vshll_high_n_u8(
uint16x8_t test_vshll_high_n_u8(uint8x16_t a) {
// CIR: cir.call @vget_high_u8
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<8 x !u8i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<8 x !u8i> -> !cir.vector<8 x !u16i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<8 x !u16i>, %{{.*}} : !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

// LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <16 x i8> [[A]], <16 x i8> [[A]], <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM-NEXT:    [[TMP0:%.*]] = zext <8 x i8> [[SHUFFLE_I]] to <8 x i16>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <8 x i16> [[TMP0]], splat (i16 3)
// LLVM:    ret <8 x i16> [[VSHLL_N]]
  return vshll_high_n_u8(a, 3);
}

// ALL-LABEL: @test_vshll_high_n_u16(
uint32x4_t test_vshll_high_n_u16(uint16x8_t a) {
// CIR: cir.call @vget_high_u16
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<4 x !u16i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<4 x !u16i> -> !cir.vector<4 x !u32i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<4 x !u32i>, %{{.*}} : !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <8 x i16> [[A]], <8 x i16> [[A]], <4 x i32> <i32 4, i32 5, i32 6, i32 7>
// LLVM-NEXT:    [[TMP0:%.*]] = bitcast <4 x i16> [[SHUFFLE_I]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
// LLVM-NEXT:    [[TMP2:%.*]] = zext <4 x i16> [[TMP1]] to <4 x i32>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <4 x i32> [[TMP2]], splat (i32 9)
// LLVM:    ret <4 x i32> [[VSHLL_N]]
  return vshll_high_n_u16(a, 9);
}

// ALL-LABEL: @test_vshll_high_n_u32(
uint64x2_t test_vshll_high_n_u32(uint32x4_t a) {
// CIR: cir.call @vget_high_u32
// CIR: cir.cast bitcast %{{.*}} : !cir.vector<8 x !s8i> -> !cir.vector<2 x !u32i>
// CIR: cir.cast integral %{{.*}} : !cir.vector<2 x !u32i> -> !cir.vector<2 x !u64i>
// CIR: cir.shift(left, %{{.*}} : !cir.vector<2 x !u64i>, %{{.*}} : !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]]) {{.*}} {
// LLVM:    [[SHUFFLE_I:%.*]] = shufflevector <4 x i32> [[A]], <4 x i32> [[A]], <2 x i32> <i32 2, i32 3>
// LLVM-NEXT:    [[TMP0:%.*]] = bitcast <2 x i32> [[SHUFFLE_I]] to <8 x i8>
// LLVM-NEXT:    [[TMP1:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
// LLVM-NEXT:    [[TMP2:%.*]] = zext <2 x i32> [[TMP1]] to <2 x i64>
// LLVM-NEXT:    [[VSHLL_N:%.*]] = shl <2 x i64> [[TMP2]], splat (i64 19)
// LLVM:    ret <2 x i64> [[VSHLL_N]]
  return vshll_high_n_u32(a, 19);
}

//===------------------------------------------------------===//
// 2.1.3.2.5. Vector shift right and narrow
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-shift-right-and-narrow
//===------------------------------------------------------===//

// ALL-LABEL: @test_vshrn_n_s16(
int8x8_t test_vshrn_n_s16(int16x8_t a) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<8 x !s16i>, %{{.*}} : !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<8 x !s16i> -> !cir.vector<8 x !s8i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = ashr <8 x i16> {{%.*}}, splat (i16 3)
// LLVM: [[NARROW:%.*]] = trunc <8 x i16> [[SHIFT]] to <8 x i8>
// LLVM: ret <8 x i8> [[NARROW]]
  return vshrn_n_s16(a, 3);
}

// ALL-LABEL: @test_vshrn_n_s32(
int16x4_t test_vshrn_n_s32(int32x4_t a) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<4 x !s32i>, %{{.*}} : !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<4 x !s32i> -> !cir.vector<4 x !s16i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = ashr <4 x i32> {{%.*}}, splat (i32 9)
// LLVM: [[NARROW:%.*]] = trunc <4 x i32> [[SHIFT]] to <4 x i16>
// LLVM: ret <4 x i16> [[NARROW]]
  return vshrn_n_s32(a, 9);
}

// ALL-LABEL: @test_vshrn_n_s64(
int32x2_t test_vshrn_n_s64(int64x2_t a) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<2 x !s64i>, %{{.*}} : !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<2 x !s64i> -> !cir.vector<2 x !s32i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = ashr <2 x i64> {{%.*}}, splat (i64 19)
// LLVM: [[NARROW:%.*]] = trunc <2 x i64> [[SHIFT]] to <2 x i32>
// LLVM: ret <2 x i32> [[NARROW]]
  return vshrn_n_s64(a, 19);
}

// ALL-LABEL: @test_vshrn_n_u16(
uint8x8_t test_vshrn_n_u16(uint16x8_t a) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<8 x !u16i>, %{{.*}} : !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<8 x !u16i> -> !cir.vector<8 x !u8i>

// LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = lshr <8 x i16> {{%.*}}, splat (i16 3)
// LLVM: [[NARROW:%.*]] = trunc <8 x i16> [[SHIFT]] to <8 x i8>
// LLVM: ret <8 x i8> [[NARROW]]
  return vshrn_n_u16(a, 3);
}

// ALL-LABEL: @test_vshrn_n_u32(
uint16x4_t test_vshrn_n_u32(uint32x4_t a) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<4 x !u32i>, %{{.*}} : !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<4 x !u32i> -> !cir.vector<4 x !u16i>

// LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = lshr <4 x i32> {{%.*}}, splat (i32 9)
// LLVM: [[NARROW:%.*]] = trunc <4 x i32> [[SHIFT]] to <4 x i16>
// LLVM: ret <4 x i16> [[NARROW]]
  return vshrn_n_u32(a, 9);
}

// ALL-LABEL: @test_vshrn_n_u64(
uint32x2_t test_vshrn_n_u64(uint64x2_t a) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !u64i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<2 x !u64i>, %{{.*}} : !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<2 x !u64i> -> !cir.vector<2 x !u32i>

// LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = lshr <2 x i64> {{%.*}}, splat (i64 19)
// LLVM: [[NARROW:%.*]] = trunc <2 x i64> [[SHIFT]] to <2 x i32>
// LLVM: ret <2 x i32> [[NARROW]]
  return vshrn_n_u64(a, 19);
}

// ALL-LABEL: @test_vshrn_high_n_s16(
int8x16_t test_vshrn_high_n_s16(int8x8_t a, int16x8_t b) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<8 x !s16i>, %{{.*}} : !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<8 x !s16i> -> !cir.vector<8 x !s8i>
// CIR: cir.call @vcombine_s8

// LLVM-SAME: <8 x i8> {{.*}} [[LOW:%.*]], <8 x i16> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = ashr <8 x i16> {{%.*}}, splat (i16 3)
// LLVM: [[NARROW:%.*]] = trunc <8 x i16> [[SHIFT]] to <8 x i8>
// LLVM: [[COMBINED:%.*]] = shufflevector <8 x i8> [[LOW]], <8 x i8> [[NARROW]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM: ret <16 x i8> [[COMBINED]]
  return vshrn_high_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vshrn_high_n_s32(
int16x8_t test_vshrn_high_n_s32(int16x4_t a, int32x4_t b) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<4 x !s32i>, %{{.*}} : !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<4 x !s32i> -> !cir.vector<4 x !s16i>
// CIR: cir.call @vcombine_s16

// LLVM-SAME: <4 x i16> {{.*}} [[LOW:%.*]], <4 x i32> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = ashr <4 x i32> {{%.*}}, splat (i32 9)
// LLVM: [[NARROW:%.*]] = trunc <4 x i32> [[SHIFT]] to <4 x i16>
// LLVM: [[COMBINED:%.*]] = shufflevector <4 x i16> [[LOW]], <4 x i16> [[NARROW]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
// LLVM: ret <8 x i16> [[COMBINED]]
  return vshrn_high_n_s32(a, b, 9);
}

// ALL-LABEL: @test_vshrn_high_n_s64(
int32x4_t test_vshrn_high_n_s64(int32x2_t a, int64x2_t b) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<2 x !s64i>, %{{.*}} : !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<2 x !s64i> -> !cir.vector<2 x !s32i>
// CIR: cir.call @vcombine_s32

// LLVM-SAME: <2 x i32> {{.*}} [[LOW:%.*]], <2 x i64> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = ashr <2 x i64> {{%.*}}, splat (i64 19)
// LLVM: [[NARROW:%.*]] = trunc <2 x i64> [[SHIFT]] to <2 x i32>
// LLVM: [[COMBINED:%.*]] = shufflevector <2 x i32> [[LOW]], <2 x i32> [[NARROW]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
// LLVM: ret <4 x i32> [[COMBINED]]
  return vshrn_high_n_s64(a, b, 19);
}

// ALL-LABEL: @test_vshrn_high_n_u16(
uint8x16_t test_vshrn_high_n_u16(uint8x8_t a, uint16x8_t b) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<8 x !u16i>, %{{.*}} : !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<8 x !u16i> -> !cir.vector<8 x !u8i>
// CIR: cir.call @vcombine_u8

// LLVM-SAME: <8 x i8> {{.*}} [[LOW:%.*]], <8 x i16> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = lshr <8 x i16> {{%.*}}, splat (i16 3)
// LLVM: [[NARROW:%.*]] = trunc <8 x i16> [[SHIFT]] to <8 x i8>
// LLVM: [[COMBINED:%.*]] = shufflevector <8 x i8> [[LOW]], <8 x i8> [[NARROW]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
// LLVM: ret <16 x i8> [[COMBINED]]
  return vshrn_high_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vshrn_high_n_u32(
uint16x8_t test_vshrn_high_n_u32(uint16x4_t a, uint32x4_t b) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<4 x !u32i>, %{{.*}} : !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<4 x !u32i> -> !cir.vector<4 x !u16i>
// CIR: cir.call @vcombine_u16

// LLVM-SAME: <4 x i16> {{.*}} [[LOW:%.*]], <4 x i32> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = lshr <4 x i32> {{%.*}}, splat (i32 9)
// LLVM: [[NARROW:%.*]] = trunc <4 x i32> [[SHIFT]] to <4 x i16>
// LLVM: [[COMBINED:%.*]] = shufflevector <4 x i16> [[LOW]], <4 x i16> [[NARROW]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
// LLVM: ret <8 x i16> [[COMBINED]]
  return vshrn_high_n_u32(a, b, 9);
}

// ALL-LABEL: @test_vshrn_high_n_u64(
uint32x4_t test_vshrn_high_n_u64(uint32x2_t a, uint64x2_t b) {
// CIR: [[TGT:%.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !u64i>
// CIR: [[SHIFT:%.*]] = cir.shift(right, [[TGT]] : !cir.vector<2 x !u64i>, %{{.*}} : !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>
// CIR: cir.cast integral [[SHIFT]] : !cir.vector<2 x !u64i> -> !cir.vector<2 x !u32i>
// CIR: cir.call @vcombine_u32

// LLVM-SAME: <2 x i32> {{.*}} [[LOW:%.*]], <2 x i64> {{.*}} [[A:%.*]])
// LLVM: [[SHIFT:%.*]] = lshr <2 x i64> {{%.*}}, splat (i64 19)
// LLVM: [[NARROW:%.*]] = trunc <2 x i64> [[SHIFT]] to <2 x i32>
// LLVM: [[COMBINED:%.*]] = shufflevector <2 x i32> [[LOW]], <2 x i32> [[NARROW]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
// LLVM: ret <4 x i32> [[COMBINED]]
  return vshrn_high_n_u64(a, b, 19);
}

//===------------------------------------------------------===//
// 2.1.3.2.6. Vector saturating shift right and narrow
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-saturating-shift-right-and-narrow
//===------------------------------------------------------===//

// ALL-LABEL: @test_vqshrun_n_s16(
uint8x8_t test_vqshrun_n_s16(int16x8_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrun"

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VQSHRUN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQSHRUN_N1:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshrun.v8i8(<8 x i16> [[VQSHRUN_N]], i32 3)
  // LLVM: ret <8 x i8> [[VQSHRUN_N1]]
  return vqshrun_n_s16(a, 3);
}

// ALL-LABEL: @test_vqshrun_n_s32(
uint16x4_t test_vqshrun_n_s32(int32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrun"

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VQSHRUN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQSHRUN_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshrun.v4i16(<4 x i32> [[VQSHRUN_N]], i32 9)
  // LLVM: ret <4 x i16> [[VQSHRUN_N1]]
  return vqshrun_n_s32(a, 9);
}

// ALL-LABEL: @test_vqshrun_n_s64(
uint32x2_t test_vqshrun_n_s64(int64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrun"

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[VQSHRUN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQSHRUN_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqshrun.v2i32(<2 x i64> [[VQSHRUN_N]], i32 19)
  // LLVM: ret <2 x i32> [[VQSHRUN_N1]]
  return vqshrun_n_s64(a, 19);
}

// ALL-LABEL: @test_vqshrunh_n_s16(
int8_t test_vqshrunh_n_s16(int16_t a) {
  // CIR: cir.vec.insert
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrun"
  // CIR: cir.vec.extract

  // LLVM-SAME: i16 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <8 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[VQSHRUNH_N_S16:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshrun.v8i8(<8 x i16> [[TMP0]], i32 8)
  // LLVM: [[TMP1:%.*]] = extractelement <8 x i8> [[VQSHRUNH_N_S16]], i64 0
  // LLVM: ret i8 [[TMP1]]
  return (int8_t)vqshrunh_n_s16(a, 8);
}

// ALL-LABEL: @test_vqshruns_n_s32(
int16_t test_vqshruns_n_s32(int32_t a) {
  // CIR: cir.vec.insert
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrun"
  // CIR: cir.vec.extract

  // LLVM-SAME: i32 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i32> poison, i32 [[A]], i64 0
  // LLVM: [[VQSHRUNS_N_S32:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshrun.v4i16(<4 x i32> [[TMP0]], i32 16)
  // LLVM: [[TMP1:%.*]] = extractelement <4 x i16> [[VQSHRUNS_N_S32]], i64 0
  // LLVM: ret i16 [[TMP1]]
  return (int16_t)vqshruns_n_s32(a, 16);
}

// ALL-LABEL: @test_vqshrund_n_s64(
int32_t test_vqshrund_n_s64(int64_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrun"

  // LLVM-SAME: i64 {{.*}} [[A:%.*]])
  // LLVM: [[VQSHRUND_N_S64:%.*]] = call i32 @llvm.aarch64.neon.sqshrun.i32(i64 [[A]], i32 32)
  // LLVM: ret i32 [[VQSHRUND_N_S64]]
  return (int32_t)vqshrund_n_s64(a, 32);
}

// ALL-LABEL: @test_vqshrun_high_n_s16(
uint8x16_t test_vqshrun_high_n_s16(uint8x8_t a, int16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrun"

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VQSHRUN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQSHRUN_N3:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshrun.v8i8(<8 x i16> [[VQSHRUN_N]], i32 3)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VQSHRUN_N3]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: ret <16 x i8> [[SHUFFLE_I]]
  return vqshrun_high_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vqshrun_high_n_s32(
uint16x8_t test_vqshrun_high_n_s32(uint16x4_t a, int32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrun"

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VQSHRUN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQSHRUN_N3:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshrun.v4i16(<4 x i32> [[VQSHRUN_N]], i32 9)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VQSHRUN_N3]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM: ret <8 x i16> [[SHUFFLE_I]]
  return vqshrun_high_n_s32(a, b, 9);
}

// ALL-LABEL: @test_vqshrun_high_n_s64(
uint32x4_t test_vqshrun_high_n_s64(uint32x2_t a, int64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrun"

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VQSHRUN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQSHRUN_N3:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqshrun.v2i32(<2 x i64> [[VQSHRUN_N]], i32 19)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VQSHRUN_N3]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM: ret <4 x i32> [[SHUFFLE_I]]
  return vqshrun_high_n_s64(a, b, 19);
}

// ALL-LABEL: @test_vqshrn_n_s16(
int8x8_t test_vqshrn_n_s16(int16x8_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrn"

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQSHRN_N1:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshrn.v8i8(<8 x i16> [[VQSHRN_N]], i32 3)
  // LLVM: ret <8 x i8> [[VQSHRN_N1]]
  return vqshrn_n_s16(a, 3);
}

// ALL-LABEL: @test_vqshrn_n_s32(
int16x4_t test_vqshrn_n_s32(int32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrn"

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQSHRN_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshrn.v4i16(<4 x i32> [[VQSHRN_N]], i32 9)
  // LLVM: ret <4 x i16> [[VQSHRN_N1]]
  return vqshrn_n_s32(a, 9);
}

// ALL-LABEL: @test_vqshrn_n_s64(
int32x2_t test_vqshrn_n_s64(int64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrn"

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQSHRN_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqshrn.v2i32(<2 x i64> [[VQSHRN_N]], i32 19)
  // LLVM: ret <2 x i32> [[VQSHRN_N1]]
  return vqshrn_n_s64(a, 19);
}

// ALL-LABEL: @test_vqshrn_n_u16(
uint8x8_t test_vqshrn_n_u16(uint16x8_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqshrn"

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQSHRN_N1:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqshrn.v8i8(<8 x i16> [[VQSHRN_N]], i32 3)
  // LLVM: ret <8 x i8> [[VQSHRN_N1]]
  return vqshrn_n_u16(a, 3);
}

// ALL-LABEL: @test_vqshrn_n_u32(
uint16x4_t test_vqshrn_n_u32(uint32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqshrn"

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQSHRN_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqshrn.v4i16(<4 x i32> [[VQSHRN_N]], i32 9)
  // LLVM: ret <4 x i16> [[VQSHRN_N1]]
  return vqshrn_n_u32(a, 9);
}

// ALL-LABEL: @test_vqshrn_n_u64(
uint32x2_t test_vqshrn_n_u64(uint64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqshrn"

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQSHRN_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.uqshrn.v2i32(<2 x i64> [[VQSHRN_N]], i32 19)
  // LLVM: ret <2 x i32> [[VQSHRN_N1]]
  return vqshrn_n_u64(a, 19);
}

// ALL-LABEL: @test_vqshrn_high_n_s16(
int8x16_t test_vqshrn_high_n_s16(int8x8_t a, int16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrn"

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQSHRN_N3:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshrn.v8i8(<8 x i16> [[VQSHRN_N]], i32 3)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VQSHRN_N3]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: ret <16 x i8> [[SHUFFLE_I]]
  return vqshrn_high_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vqshrn_high_n_s32(
int16x8_t test_vqshrn_high_n_s32(int16x4_t a, int32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrn"

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQSHRN_N3:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshrn.v4i16(<4 x i32> [[VQSHRN_N]], i32 9)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VQSHRN_N3]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM: ret <8 x i16> [[SHUFFLE_I]]
  return vqshrn_high_n_s32(a, b, 9);
}

// ALL-LABEL: @test_vqshrn_high_n_s64(
int32x4_t test_vqshrn_high_n_s64(int32x2_t a, int64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrn"

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQSHRN_N3:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqshrn.v2i32(<2 x i64> [[VQSHRN_N]], i32 19)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VQSHRN_N3]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM: ret <4 x i32> [[SHUFFLE_I]]
  return vqshrn_high_n_s64(a, b, 19);
}

// ALL-LABEL: @test_vqshrn_high_n_u16(
uint8x16_t test_vqshrn_high_n_u16(uint8x8_t a, uint16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqshrn"

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQSHRN_N3:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqshrn.v8i8(<8 x i16> [[VQSHRN_N]], i32 3)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VQSHRN_N3]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: ret <16 x i8> [[SHUFFLE_I]]
  return vqshrn_high_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vqshrn_high_n_u32(
uint16x8_t test_vqshrn_high_n_u32(uint16x4_t a, uint32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqshrn"

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQSHRN_N3:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqshrn.v4i16(<4 x i32> [[VQSHRN_N]], i32 9)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VQSHRN_N3]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM: ret <8 x i16> [[SHUFFLE_I]]
  return vqshrn_high_n_u32(a, b, 9);
}

// ALL-LABEL: @test_vqshrn_high_n_u64(
uint32x4_t test_vqshrn_high_n_u64(uint32x2_t a, uint64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqshrn"

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VQSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQSHRN_N3:%.*]] = call <2 x i32> @llvm.aarch64.neon.uqshrn.v2i32(<2 x i64> [[VQSHRN_N]], i32 19)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VQSHRN_N3]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM: ret <4 x i32> [[SHUFFLE_I]]
  return vqshrn_high_n_u64(a, b, 19);
}

// ALL-LABEL: @test_vqshrnh_n_s16(
int8_t test_vqshrnh_n_s16(int16_t a) {
  // CIR: cir.vec.insert
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrn"
  // CIR: cir.vec.extract

  // LLVM-SAME: i16 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <8 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[VQSHRNH_N_S16:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqshrn.v8i8(<8 x i16> [[TMP0]], i32 8)
  // LLVM: [[TMP1:%.*]] = extractelement <8 x i8> [[VQSHRNH_N_S16]], i64 0
  // LLVM: ret i8 [[TMP1]]
  return (int8_t)vqshrnh_n_s16(a, 8);
}

// ALL-LABEL: @test_vqshrns_n_s32(
int16_t test_vqshrns_n_s32(int32_t a) {
  // CIR: cir.vec.insert
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrn"
  // CIR: cir.vec.extract

  // LLVM-SAME: i32 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i32> poison, i32 [[A]], i64 0
  // LLVM: [[VQSHRNS_N_S32:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqshrn.v4i16(<4 x i32> [[TMP0]], i32 16)
  // LLVM: [[TMP1:%.*]] = extractelement <4 x i16> [[VQSHRNS_N_S32]], i64 0
  // LLVM: ret i16 [[TMP1]]
  return (int16_t)vqshrns_n_s32(a, 16);
}

// ALL-LABEL: @test_vqshrnd_n_s64(
int32_t test_vqshrnd_n_s64(int64_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqshrn"

  // LLVM-SAME: i64 {{.*}} [[A:%.*]])
  // LLVM: [[VQSHRND_N_S64:%.*]] = call i32 @llvm.aarch64.neon.sqshrn.i32(i64 [[A]], i32 32)
  // LLVM: ret i32 [[VQSHRND_N_S64]]
  return (int32_t)vqshrnd_n_s64(a, 32);
}

// ALL-LABEL: @test_vqshrnh_n_u16(
uint8_t test_vqshrnh_n_u16(uint16_t a) {
  // CIR: cir.vec.insert
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqshrn"
  // CIR: cir.vec.extract

  // LLVM-SAME: i16 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <8 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[VQSHRNH_N_U16:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqshrn.v8i8(<8 x i16> [[TMP0]], i32 8)
  // LLVM: [[TMP1:%.*]] = extractelement <8 x i8> [[VQSHRNH_N_U16]], i64 0
  // LLVM: ret i8 [[TMP1]]
  return (uint8_t)vqshrnh_n_u16(a, 8);
}

// ALL-LABEL: @test_vqshrns_n_u32(
uint16_t test_vqshrns_n_u32(uint32_t a) {
  // CIR: cir.vec.insert
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqshrn"
  // CIR: cir.vec.extract

  // LLVM-SAME: i32 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i32> poison, i32 [[A]], i64 0
  // LLVM: [[VQSHRNS_N_U32:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqshrn.v4i16(<4 x i32> [[TMP0]], i32 16)
  // LLVM: [[TMP1:%.*]] = extractelement <4 x i16> [[VQSHRNS_N_U32]], i64 0
  // LLVM: ret i16 [[TMP1]]
  return (uint16_t)vqshrns_n_u32(a, 16);
}

// ALL-LABEL: @test_vqshrnd_n_u64(
uint32_t test_vqshrnd_n_u64(uint64_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqshrn"

  // LLVM-SAME: i64 {{.*}} [[A:%.*]])
  // LLVM: [[VQSHRND_N_U64:%.*]] = call i32 @llvm.aarch64.neon.uqshrn.i32(i64 [[A]], i32 32)
  // LLVM: ret i32 [[VQSHRND_N_U64]]
  return (uint32_t)vqshrnd_n_u64(a, 32);
}

//===------------------------------------------------------===//
// 2.1.3.2.8. Vector rounding shift right and narrow
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-rounding-shift-right-and-narrow
//===------------------------------------------------------===//

// ALL-LABEL: @test_vrshrn_n_s16(
int8x8_t test_vrshrn_n_s16(int16x8_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !s32i) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VRSHRN_N1:%.*]] = call <8 x i8> @llvm.aarch64.neon.rshrn.v8i8(<8 x i16> [[VRSHRN_N]], i32 3)
  // LLVM: ret <8 x i8> [[VRSHRN_N1]]
  return vrshrn_n_s16(a, 3);
}

// ALL-LABEL: @test_vrshrn_n_s32(
int16x4_t test_vrshrn_n_s32(int32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !s32i) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VRSHRN_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.rshrn.v4i16(<4 x i32> [[VRSHRN_N]], i32 9)
  // LLVM: ret <4 x i16> [[VRSHRN_N1]]
  return vrshrn_n_s32(a, 9);
}

// ALL-LABEL: @test_vrshrn_n_s64(
int32x2_t test_vrshrn_n_s64(int64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s64i>, !s32i) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VRSHRN_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.rshrn.v2i32(<2 x i64> [[VRSHRN_N]], i32 19)
  // LLVM: ret <2 x i32> [[VRSHRN_N1]]
  return vrshrn_n_s64(a, 19);
}

// ALL-LABEL: @test_vrshrn_n_u16(
uint8x8_t test_vrshrn_n_u16(uint16x8_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !s32i) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VRSHRN_N1:%.*]] = call <8 x i8> @llvm.aarch64.neon.rshrn.v8i8(<8 x i16> [[VRSHRN_N]], i32 3)
  // LLVM: ret <8 x i8> [[VRSHRN_N1]]
  return vrshrn_n_u16(a, 3);
}

// ALL-LABEL: @test_vrshrn_n_u32(
uint16x4_t test_vrshrn_n_u32(uint32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !s32i) -> !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VRSHRN_N1:%.*]] = call <4 x i16> @llvm.aarch64.neon.rshrn.v4i16(<4 x i32> [[VRSHRN_N]], i32 9)
  // LLVM: ret <4 x i16> [[VRSHRN_N1]]
  return vrshrn_n_u32(a, 9);
}

// ALL-LABEL: @test_vrshrn_n_u64(
uint32x2_t test_vrshrn_n_u64(uint64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u64i>, !s32i) -> !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VRSHRN_N1:%.*]] = call <2 x i32> @llvm.aarch64.neon.rshrn.v2i32(<2 x i64> [[VRSHRN_N]], i32 19)
  // LLVM: ret <2 x i32> [[VRSHRN_N1]]
  return vrshrn_n_u64(a, 19);
}

// ALL-LABEL: @test_vrshrn_high_n_s16(
int8x16_t test_vrshrn_high_n_s16(int8x8_t a, int16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !s32i) -> !cir.vector<8 x !s8i>
  // CIR: cir.call @vcombine_s8

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VRSHRN_N3:%.*]] = call <8 x i8> @llvm.aarch64.neon.rshrn.v8i8(<8 x i16> [[VRSHRN_N]], i32 3)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VRSHRN_N3]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: ret <16 x i8> [[SHUFFLE_I]]
  return vrshrn_high_n_s16(a, b, 3);
}

// ALL-LABEL: @test_vrshrn_high_n_s32(
int16x8_t test_vrshrn_high_n_s32(int16x4_t a, int32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !s32i) -> !cir.vector<4 x !s16i>
  // CIR: cir.call @vcombine_s16

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VRSHRN_N3:%.*]] = call <4 x i16> @llvm.aarch64.neon.rshrn.v4i16(<4 x i32> [[VRSHRN_N]], i32 9)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VRSHRN_N3]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM: ret <8 x i16> [[SHUFFLE_I]]
  return vrshrn_high_n_s32(a, b, 9);
}

// ALL-LABEL: @test_vrshrn_high_n_s64(
int32x4_t test_vrshrn_high_n_s64(int32x2_t a, int64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s64i>, !s32i) -> !cir.vector<2 x !s32i>
  // CIR: cir.call @vcombine_s32

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VRSHRN_N3:%.*]] = call <2 x i32> @llvm.aarch64.neon.rshrn.v2i32(<2 x i64> [[VRSHRN_N]], i32 19)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VRSHRN_N3]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM: ret <4 x i32> [[SHUFFLE_I]]
  return vrshrn_high_n_s64(a, b, 19);
}

// ALL-LABEL: @test_vrshrn_high_n_u16(
uint8x16_t test_vrshrn_high_n_u16(uint8x8_t a, uint16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !s32i) -> !cir.vector<8 x !u8i>
  // CIR: cir.call @vcombine_u8

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VRSHRN_N3:%.*]] = call <8 x i8> @llvm.aarch64.neon.rshrn.v8i8(<8 x i16> [[VRSHRN_N]], i32 3)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VRSHRN_N3]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: ret <16 x i8> [[SHUFFLE_I]]
  return vrshrn_high_n_u16(a, b, 3);
}

// ALL-LABEL: @test_vrshrn_high_n_u32(
uint16x8_t test_vrshrn_high_n_u32(uint16x4_t a, uint32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !s32i) -> !cir.vector<4 x !u16i>
  // CIR: cir.call @vcombine_u16

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VRSHRN_N3:%.*]] = call <4 x i16> @llvm.aarch64.neon.rshrn.v4i16(<4 x i32> [[VRSHRN_N]], i32 9)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VRSHRN_N3]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM: ret <8 x i16> [[SHUFFLE_I]]
  return vrshrn_high_n_u32(a, b, 9);
}

// ALL-LABEL: @test_vrshrn_high_n_u64(
uint32x4_t test_vrshrn_high_n_u64(uint32x2_t a, uint64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.rshrn" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u64i>, !s32i) -> !cir.vector<2 x !u32i>
  // CIR: cir.call @vcombine_u32

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VRSHRN_N:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VRSHRN_N3:%.*]] = call <2 x i32> @llvm.aarch64.neon.rshrn.v2i32(<2 x i64> [[VRSHRN_N]], i32 19)
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VRSHRN_N3]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM: ret <4 x i32> [[SHUFFLE_I]]
  return vrshrn_high_n_u64(a, b, 19);
}

//===------------------------------------------------------===//
// 2.1.1.2.6 Saturating multiply
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#saturating-multiply
//===------------------------------------------------------===//

// ALL-LABEL: @test_vqdmulh_s16(
int16x4_t test_vqdmulh_s16(int16x4_t a, int16x4_t b) {
  // CIR: cir.call @vqdmulh_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[VQDMULH_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQDMULH_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQDMULH_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqdmulh.v4i16(<4 x i16> [[VQDMULH_V_I]], <4 x i16> [[VQDMULH_V1_I]])
  // LLVM: [[VQDMULH_V3_I:%.*]] = bitcast <4 x i16> [[VQDMULH_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQDMULH_V3_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vqdmulh_s16(a, b);
}

// ALL-LABEL: @test_vqdmulh_s32(
int32x2_t test_vqdmulh_s32(int32x2_t a, int32x2_t b) {
  // CIR: cir.call @vqdmulh_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[VQDMULH_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQDMULH_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQDMULH_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqdmulh.v2i32(<2 x i32> [[VQDMULH_V_I]], <2 x i32> [[VQDMULH_V1_I]])
  // LLVM: [[VQDMULH_V3_I:%.*]] = bitcast <2 x i32> [[VQDMULH_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQDMULH_V3_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vqdmulh_s32(a, b);
}

// ALL-LABEL: @test_vqdmulhq_s16(
int16x8_t test_vqdmulhq_s16(int16x8_t a, int16x8_t b) {
  // CIR: cir.call @vqdmulhq_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VQDMULHQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQDMULHQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQDMULHQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqdmulh.v8i16(<8 x i16> [[VQDMULHQ_V_I]], <8 x i16> [[VQDMULHQ_V1_I]])
  // LLVM: [[VQDMULHQ_V3_I:%.*]] = bitcast <8 x i16> [[VQDMULHQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQDMULHQ_V3_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vqdmulhq_s16(a, b);
}

// ALL-LABEL: @test_vqdmulhq_s32(
int32x4_t test_vqdmulhq_s32(int32x4_t a, int32x4_t b) {
  // CIR: cir.call @vqdmulhq_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VQDMULHQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQDMULHQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQDMULHQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqdmulh.v4i32(<4 x i32> [[VQDMULHQ_V_I]], <4 x i32> [[VQDMULHQ_V1_I]])
  // LLVM: [[VQDMULHQ_V3_I:%.*]] = bitcast <4 x i32> [[VQDMULHQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQDMULHQ_V3_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vqdmulhq_s32(a, b);
}

// ALL-LABEL: @test_vqrdmulh_s16(
int16x4_t test_vqrdmulh_s16(int16x4_t a, int16x4_t b) {
  // CIR: cir.call @vqrdmulh_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[VQRDMULH_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQRDMULH_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQRDMULH_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrdmulh.v4i16(<4 x i16> [[VQRDMULH_V_I]], <4 x i16> [[VQRDMULH_V1_I]])
  // LLVM: [[VQRDMULH_V3_I:%.*]] = bitcast <4 x i16> [[VQRDMULH_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRDMULH_V3_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vqrdmulh_s16(a, b);
}

// ALL-LABEL: @test_vqrdmulh_s32(
int32x2_t test_vqrdmulh_s32(int32x2_t a, int32x2_t b) {
  // CIR: cir.call @vqrdmulh_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[VQRDMULH_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQRDMULH_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQRDMULH_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrdmulh.v2i32(<2 x i32> [[VQRDMULH_V_I]], <2 x i32> [[VQRDMULH_V1_I]])
  // LLVM: [[VQRDMULH_V3_I:%.*]] = bitcast <2 x i32> [[VQRDMULH_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRDMULH_V3_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vqrdmulh_s32(a, b);
}

// ALL-LABEL: @test_vqrdmulhq_s16(
int16x8_t test_vqrdmulhq_s16(int16x8_t a, int16x8_t b) {
  // CIR: cir.call @vqrdmulhq_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VQRDMULHQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqrdmulh.v8i16(<8 x i16> [[VQRDMULHQ_V_I]], <8 x i16> [[VQRDMULHQ_V1_I]])
  // LLVM: [[VQRDMULHQ_V3_I:%.*]] = bitcast <8 x i16> [[VQRDMULHQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRDMULHQ_V3_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vqrdmulhq_s16(a, b);
}

// ALL-LABEL: @test_vqrdmulhq_s32(
int32x4_t test_vqrdmulhq_s32(int32x4_t a, int32x4_t b) {
  // CIR: cir.call @vqrdmulhq_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VQRDMULHQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqrdmulh.v4i32(<4 x i32> [[VQRDMULHQ_V_I]], <4 x i32> [[VQRDMULHQ_V1_I]])
  // LLVM: [[VQRDMULHQ_V3_I:%.*]] = bitcast <4 x i32> [[VQRDMULHQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRDMULHQ_V3_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vqrdmulhq_s32(a, b);
}

// ALL-LABEL: @test_vqdmulhh_s16(
int16_t test_vqdmulhh_s16(int16_t a, int16_t b) {
  // CIR: cir.call @vqdmulhh_s16(
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>

  // LLVM-SAME: i16 {{.*}} [[A:%.*]], i16 {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[B]], i64 0
  // LLVM: [[VQDMULHH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqdmulh.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQDMULHH_S16_I]], i64 0
  // LLVM: ret i16 [[TMP2]]
  return vqdmulhh_s16(a, b);
}

// ALL-LABEL: @test_vqdmulhs_s32(
int32_t test_vqdmulhs_s32(int32_t a, int32_t b) {
  // CIR: cir.call @vqdmulhs_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh" %{{.*}}, %{{.*}} : (!s32i, !s32i) -> !s32i

  // LLVM-SAME: i32 {{.*}} [[A:%.*]], i32 {{.*}} [[B:%.*]])
  // LLVM: [[VQDMULHS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqdmulh.i32(i32 [[A]], i32 [[B]])
  // LLVM: ret i32 [[VQDMULHS_S32_I]]
  return vqdmulhs_s32(a, b);
}

// ALL-LABEL: @test_vqrdmulhh_s16(
int16_t test_vqrdmulhh_s16(int16_t a, int16_t b) {
  // CIR: cir.call @vqrdmulhh_s16(
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>

  // LLVM-SAME: i16 {{.*}} [[A:%.*]], i16 {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[B]], i64 0
  // LLVM: [[VQRDMULHH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrdmulh.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQRDMULHH_S16_I]], i64 0
  // LLVM: ret i16 [[TMP2]]
  return vqrdmulhh_s16(a, b);
}

// ALL-LABEL: @test_vqrdmulhs_s32(
int32_t test_vqrdmulhs_s32(int32_t a, int32_t b) {
  // CIR: cir.call @vqrdmulhs_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh" %{{.*}}, %{{.*}} : (!s32i, !s32i) -> !s32i

  // LLVM-SAME: i32 {{.*}} [[A:%.*]], i32 {{.*}} [[B:%.*]])
  // LLVM: [[VQRDMULHS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqrdmulh.i32(i32 [[A]], i32 [[B]])
  // LLVM: ret i32 [[VQRDMULHS_S32_I]]
  return vqrdmulhs_s32(a, b);
}

//===------------------------------------------------------===//
// 2.1.1.6.5 Absolute value
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#absolute-value
//===------------------------------------------------------===//

// ALL-LABEL: @test_vabs_s64(
int64x1_t test_vabs_s64(int64x1_t a) {
  // CIR: cir.call @vabs_s64(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.abs" %{{.*}} : (!cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VABS1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.abs.v1i64(<1 x i64> [[VABS_I]])
  // LLVM: ret <1 x i64> [[VABS1_I]]
  return vabs_s64(a);
}

// ALL-LABEL: @test_vabs_f64(
float64x1_t test_vabs_f64(float64x1_t a) {
  // CIR: cir.call @vabs_f64(
  // CIR: cir.fabs %{{.*}} : !cir.vector<1 x !cir.double>

  // LLVM-SAME: <1 x double> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
  // LLVM: [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
  // LLVM: [[VABS1_I:%.*]] = call <1 x double> @llvm.fabs.v1f64(<1 x double> [[VABS_I]])
  // LLVM: ret <1 x double> [[VABS1_I]]
  return vabs_f64(a);
}

// ALL-LABEL: @test_vabs_s8(
int8x8_t test_vabs_s8(int8x8_t a) {
  // CIR: cir.call @vabs_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.abs" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VABS_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.abs.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VABS_I]]
  return vabs_s8(a);
}

// ALL-LABEL: @test_vabsq_s8(
int8x16_t test_vabsq_s8(int8x16_t a) {
  // CIR: cir.call @vabsq_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.abs" %{{.*}} : (!cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VABS_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.abs.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VABS_I]]
  return vabsq_s8(a);
}

// ALL-LABEL: @test_vabs_s16(
int16x4_t test_vabs_s16(int16x4_t a) {
  // CIR: cir.call @vabs_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.abs" %{{.*}} : (!cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VABS1_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.abs.v4i16(<4 x i16> [[VABS_I]])
  // LLVM: ret <4 x i16> [[VABS1_I]]
  return vabs_s16(a);
}

// ALL-LABEL: @test_vabsq_s16(
int16x8_t test_vabsq_s16(int16x8_t a) {
  // CIR: cir.call @vabsq_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.abs" %{{.*}} : (!cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VABS1_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.abs.v8i16(<8 x i16> [[VABS_I]])
  // LLVM: ret <8 x i16> [[VABS1_I]]
  return vabsq_s16(a);
}

// ALL-LABEL: @test_vabs_s32(
int32x2_t test_vabs_s32(int32x2_t a) {
  // CIR: cir.call @vabs_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.abs" %{{.*}} : (!cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VABS1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.abs.v2i32(<2 x i32> [[VABS_I]])
  // LLVM: ret <2 x i32> [[VABS1_I]]
  return vabs_s32(a);
}

// ALL-LABEL: @test_vabsq_s32(
int32x4_t test_vabsq_s32(int32x4_t a) {
  // CIR: cir.call @vabsq_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.abs" %{{.*}} : (!cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VABS1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.abs.v4i32(<4 x i32> [[VABS_I]])
  // LLVM: ret <4 x i32> [[VABS1_I]]
  return vabsq_s32(a);
}

// ALL-LABEL: @test_vabsq_s64(
int64x2_t test_vabsq_s64(int64x2_t a) {
  // CIR: cir.call @vabsq_s64(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.abs" %{{.*}} : (!cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VABS1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.abs.v2i64(<2 x i64> [[VABS_I]])
  // LLVM: ret <2 x i64> [[VABS1_I]]
  return vabsq_s64(a);
}

// ALL-LABEL: @test_vabs_f32(
float32x2_t test_vabs_f32(float32x2_t a) {
  // CIR: cir.call @vabs_f32(
  // CIR: cir.fabs %{{.*}} : !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
  // LLVM: [[VABS1_I:%.*]] = call <2 x float> @llvm.fabs.v2f32(<2 x float> [[VABS_I]])
  // LLVM: ret <2 x float> [[VABS1_I]]
  return vabs_f32(a);
}

// ALL-LABEL: @test_vabsq_f32(
float32x4_t test_vabsq_f32(float32x4_t a) {
  // CIR: cir.call @vabsq_f32(
  // CIR: cir.fabs %{{.*}} : !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
  // LLVM: [[VABS1_I:%.*]] = call <4 x float> @llvm.fabs.v4f32(<4 x float> [[VABS_I]])
  // LLVM: ret <4 x float> [[VABS1_I]]
  return vabsq_f32(a);
}

// ALL-LABEL: @test_vabsq_f64(
float64x2_t test_vabsq_f64(float64x2_t a) {
  // CIR: cir.call @vabsq_f64(
  // CIR: cir.fabs %{{.*}} : !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
  // LLVM: [[VABS_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
  // LLVM: [[VABS1_I:%.*]] = call <2 x double> @llvm.fabs.v2f64(<2 x double> [[VABS_I]])
  // LLVM: ret <2 x double> [[VABS1_I]]
  return vabsq_f64(a);
}

//===------------------------------------------------------===//
// 2.1.1.6.6 Saturating absolute value
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#saturating-absolute-value
//===------------------------------------------------------===//

// ALL-LABEL: @test_vqabsb_s8(
int8_t test_vqabsb_s8(int8_t a) {
  // CIR: cir.call @vqabsb_s8(
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !s8i>

  // LLVM-SAME: i8 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <8 x i8> poison, i8 [[A]], i64 0
  // LLVM: [[VQABSB_S8_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqabs.v8i8(<8 x i8> [[TMP0]])
  // LLVM: [[TMP1:%.*]] = extractelement <8 x i8> [[VQABSB_S8_I]], i64 0
  // LLVM: ret i8 [[TMP1]]
  return (int8_t)vqabsb_s8(a);
}

// ALL-LABEL: @test_vqabsh_s16(
int16_t test_vqabsh_s16(int16_t a) {
  // CIR: cir.call @vqabsh_s16(
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>

  // LLVM-SAME: i16 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[VQABSH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqabs.v4i16(<4 x i16> [[TMP0]])
  // LLVM: [[TMP1:%.*]] = extractelement <4 x i16> [[VQABSH_S16_I]], i64 0
  // LLVM: ret i16 [[TMP1]]
  return (int16_t)vqabsh_s16(a);
}

// ALL-LABEL: @test_vqabss_s32(
int32_t test_vqabss_s32(int32_t a) {
  // CIR: cir.call @vqabss_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!s32i) -> !s32i

  // LLVM-SAME: i32 {{.*}} [[A:%.*]])
  // LLVM: [[VQABSS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqabs.i32(i32 [[A]])
  // LLVM: ret i32 [[VQABSS_S32_I]]
  return (int32_t)vqabss_s32(a);
}

// ALL-LABEL: @test_vqabsd_s64(
int64_t test_vqabsd_s64(int64_t a) {
  // CIR: cir.call @vqabsd_s64(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!s64i) -> !s64i

  // LLVM-SAME: i64 {{.*}} [[A:%.*]])
  // LLVM: [[VQABSD_S64_I:%.*]] = call i64 @llvm.aarch64.neon.sqabs.i64(i64 [[A]])
  // LLVM: ret i64 [[VQABSD_S64_I]]
  return (int64_t)vqabsd_s64(a);
}

// ALL-LABEL: @test_vqabs_s64(
int64x1_t test_vqabs_s64(int64x1_t a) {
  // CIR: cir.call @vqabs_s64(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
  // LLVM: [[VQABS_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VQABS_V1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.sqabs.v1i64(<1 x i64> [[VQABS_V_I]])
  // LLVM: [[VQABS_V2_I:%.*]] = bitcast <1 x i64> [[VQABS_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VQABS_V2_I]] to i64
  // LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP1]], i64 0
  // LLVM: ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vqabs_s64(a);
}

// ALL-LABEL: @test_vqabs_s8(
int8x8_t test_vqabs_s8(int8x8_t a) {
  // CIR: cir.call @vqabs_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VQABS_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqabs.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VQABS_V_I]]
  return vqabs_s8(a);
}

// ALL-LABEL: @test_vqabsq_s8(
int8x16_t test_vqabsq_s8(int8x16_t a) {
  // CIR: cir.call @vqabsq_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VQABSQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.sqabs.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VQABSQ_V_I]]
  return vqabsq_s8(a);
}

// ALL-LABEL: @test_vqabs_s16(
int16x4_t test_vqabs_s16(int16x4_t a) {
  // CIR: cir.call @vqabs_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[VQABS_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQABS_V1_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqabs.v4i16(<4 x i16> [[VQABS_V_I]])
  // LLVM: [[VQABS_V2_I:%.*]] = bitcast <4 x i16> [[VQABS_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VQABS_V2_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP1]]
  return vqabs_s16(a);
}

// ALL-LABEL: @test_vqabsq_s16(
int16x8_t test_vqabsq_s16(int16x8_t a) {
  // CIR: cir.call @vqabsq_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VQABSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQABSQ_V1_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqabs.v8i16(<8 x i16> [[VQABSQ_V_I]])
  // LLVM: [[VQABSQ_V2_I:%.*]] = bitcast <8 x i16> [[VQABSQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VQABSQ_V2_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP1]]
  return vqabsq_s16(a);
}

// ALL-LABEL: @test_vqabs_s32(
int32x2_t test_vqabs_s32(int32x2_t a) {
  // CIR: cir.call @vqabs_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[VQABS_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQABS_V1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqabs.v2i32(<2 x i32> [[VQABS_V_I]])
  // LLVM: [[VQABS_V2_I:%.*]] = bitcast <2 x i32> [[VQABS_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VQABS_V2_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP1]]
  return vqabs_s32(a);
}

// ALL-LABEL: @test_vqabsq_s32(
int32x4_t test_vqabsq_s32(int32x4_t a) {
  // CIR: cir.call @vqabsq_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VQABSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQABSQ_V1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqabs.v4i32(<4 x i32> [[VQABSQ_V_I]])
  // LLVM: [[VQABSQ_V2_I:%.*]] = bitcast <4 x i32> [[VQABSQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VQABSQ_V2_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP1]]
  return vqabsq_s32(a);
}

// ALL-LABEL: @test_vqabsq_s64(
int64x2_t test_vqabsq_s64(int64x2_t a) {
  // CIR: cir.call @vqabsq_s64(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqabs" %{{.*}} : (!cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[VQABSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQABSQ_V1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.sqabs.v2i64(<2 x i64> [[VQABSQ_V_I]])
  // LLVM: [[VQABSQ_V2_I:%.*]] = bitcast <2 x i64> [[VQABSQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VQABSQ_V2_I]] to <2 x i64>
  // LLVM: ret <2 x i64> [[TMP1]]
  return vqabsq_s64(a);
}

//===------------------------------------------------------===//
// 2.1.1.10.1 Reciprocal estimate
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#reciprocal-estimate
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vrecps_f32(
// CIR-LABEL: @vrecps_f32(
float32x2_t test_vrecps_f32(float32x2_t v1, float32x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecps" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x float> {{.*}} [[V1:%.*]], <2 x float> {{.*}} [[V2:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x float> [[V1]] to <2 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x float> [[V2]] to <2 x i32>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
  // LLVM: [[VRECPS_V_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
  // LLVM: [[VRECPS_V1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
  // LLVM: [[VRECPS_V2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.frecps.v2f32(<2 x float> [[VRECPS_V_I]], <2 x float> [[VRECPS_V1_I]])
  // LLVM: [[VRECPS_V3_I:%.*]] = bitcast <2 x float> [[VRECPS_V2_I]] to <8 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <8 x i8> [[VRECPS_V3_I]] to <2 x i32>
  // LLVM: [[TMP5:%.*]] = bitcast <2 x i32> [[TMP4]] to <2 x float>
  // LLVM: ret <2 x float> [[TMP5]]
  return vrecps_f32(v1, v2);
}

// LLVM-LABEL: @test_vrecpsq_f32(
// CIR-LABEL: @vrecpsq_f32(
float32x4_t test_vrecpsq_f32(float32x4_t v1, float32x4_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecps" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x float> {{.*}} [[V1:%.*]], <4 x float> {{.*}} [[V2:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x float> [[V1]] to <4 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x float> [[V2]] to <4 x i32>
  // LLVM: [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
  // LLVM: [[VRECPSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
  // LLVM: [[VRECPSQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
  // LLVM: [[VRECPSQ_V2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.frecps.v4f32(<4 x float> [[VRECPSQ_V_I]], <4 x float> [[VRECPSQ_V1_I]])
  // LLVM: [[VRECPSQ_V3_I:%.*]] = bitcast <4 x float> [[VRECPSQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <16 x i8> [[VRECPSQ_V3_I]] to <4 x i32>
  // LLVM: [[TMP5:%.*]] = bitcast <4 x i32> [[TMP4]] to <4 x float>
  // LLVM: ret <4 x float> [[TMP5]]
  return vrecpsq_f32(v1, v2);
}

// LLVM-LABEL: @test_vrecpsq_f64(
// CIR-LABEL: @vrecpsq_f64(
float64x2_t test_vrecpsq_f64(float64x2_t v1, float64x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecps" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x double> {{.*}} [[V1:%.*]], <2 x double> {{.*}} [[V2:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x double> [[V1]] to <2 x i64>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x double> [[V2]] to <2 x i64>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
  // LLVM: [[VRECPSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
  // LLVM: [[VRECPSQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
  // LLVM: [[VRECPSQ_V2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.frecps.v2f64(<2 x double> [[VRECPSQ_V_I]], <2 x double> [[VRECPSQ_V1_I]])
  // LLVM: [[VRECPSQ_V3_I:%.*]] = bitcast <2 x double> [[VRECPSQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <16 x i8> [[VRECPSQ_V3_I]] to <2 x i64>
  // LLVM: [[TMP5:%.*]] = bitcast <2 x i64> [[TMP4]] to <2 x double>
  // LLVM: ret <2 x double> [[TMP5]]
  return vrecpsq_f64(v1, v2);
}

// LLVM-LABEL: @test_vrecpss_f32(
// CIR-LABEL: @vrecpss_f32(
float32_t test_vrecpss_f32(float32_t a, float32_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecps" %{{.*}}, %{{.*}} : (!cir.float, !cir.float) -> !cir.float

  // LLVM-SAME: float {{.*}} [[A:%.*]], float {{.*}} [[B:%.*]])
  // LLVM: [[VRECPS_I:%.*]] = call float @llvm.aarch64.neon.frecps.f32(float [[A]], float [[B]])
  // LLVM: ret float [[VRECPS_I]]
  return vrecpss_f32(a, b);
}

// LLVM-LABEL: @test_vrecpsd_f64(
// CIR-LABEL: @vrecpsd_f64(
float64_t test_vrecpsd_f64(float64_t a, float64_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecps" %{{.*}}, %{{.*}} : (!cir.double, !cir.double) -> !cir.double

  // LLVM-SAME: double {{.*}} [[A:%.*]], double {{.*}} [[B:%.*]])
  // LLVM: [[VRECPS_I:%.*]] = call double @llvm.aarch64.neon.frecps.f64(double [[A]], double [[B]])
  // LLVM: ret double [[VRECPS_I]]
  return vrecpsd_f64(a, b);
}

// LLVM-LABEL: @test_vrecpes_f32(
// CIR-LABEL: @vrecpes_f32(
float32_t test_vrecpes_f32(float32_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecpe" %{{.*}} : (!cir.float) -> !cir.float

  // LLVM-SAME: float {{.*}} [[A:%.*]])
  // LLVM: [[VRECPES_F32_I:%.*]] = call float @llvm.aarch64.neon.frecpe.f32(float [[A]])
  // LLVM: ret float [[VRECPES_F32_I]]
  return vrecpes_f32(a);
}

// LLVM-LABEL: @test_vrecped_f64(
// CIR-LABEL: @vrecped_f64(
float64_t test_vrecped_f64(float64_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecpe" %{{.*}} : (!cir.double) -> !cir.double

  // LLVM-SAME: double {{.*}} [[A:%.*]])
  // LLVM: [[VRECPED_F64_I:%.*]] = call double @llvm.aarch64.neon.frecpe.f64(double [[A]])
  // LLVM: ret double [[VRECPED_F64_I]]
  return vrecped_f64(a);
}

// LLVM-LABEL: @test_vrecpe_f64(
// CIR-LABEL: @vrecpe_f64(
float64x1_t test_vrecpe_f64(float64x1_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecpe" %{{.*}} : (!cir.vector<1 x !cir.double>) -> !cir.vector<1 x !cir.double>

  // LLVM-SAME: <1 x double> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
  // LLVM: [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
  // LLVM: [[VRECPE_V_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
  // LLVM: [[VRECPE_V1_I:%.*]] = call <1 x double> @llvm.aarch64.neon.frecpe.v1f64(<1 x double> [[VRECPE_V_I]])
  // LLVM: ret <1 x double> [[VRECPE_V1_I]]
  return vrecpe_f64(a);
}

// LLVM-LABEL: @test_vrecps_f64(
// CIR-LABEL: @vrecps_f64(
float64x1_t test_vrecps_f64(float64x1_t a, float64x1_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecps" %{{.*}}, %{{.*}} : (!cir.vector<1 x !cir.double>, !cir.vector<1 x !cir.double>) -> !cir.vector<1 x !cir.double>

  // LLVM-SAME: <1 x double> {{.*}} [[A:%.*]], <1 x double> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
  // LLVM: [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
  // LLVM: [[TMP1:%.*]] = bitcast <1 x double> [[B]] to i64
  // LLVM: [[__P1_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP1]], i64 0
  // LLVM: [[TMP2:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <1 x i64> [[__P1_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
  // LLVM: [[VRECPS_V_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <1 x double>
  // LLVM: [[VRECPS_V1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <1 x double>
  // LLVM: [[VRECPS_V2_I:%.*]] = call <1 x double> @llvm.aarch64.neon.frecps.v1f64(<1 x double> [[VRECPS_V_I]], <1 x double> [[VRECPS_V1_I]])
  // LLVM: [[VRECPS_V3_I:%.*]] = bitcast <1 x double> [[VRECPS_V2_I]] to <8 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <8 x i8> [[VRECPS_V3_I]] to i64
  // LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP4]], i64 0
  // LLVM: [[TMP5:%.*]] = bitcast <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]] to <1 x double>
  // LLVM: ret <1 x double> [[TMP5]]
  return vrecps_f64(a, b);
}

// LLVM-LABEL: @test_vrecpe_f32(
// CIR-LABEL: @vrecpe_f32(
float32x2_t test_vrecpe_f32(float32x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecpe" %{{.*}} : (!cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
  // LLVM: [[VRECPE_V_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
  // LLVM: [[VRECPE_V1_I:%.*]] = call <2 x float> @llvm.aarch64.neon.frecpe.v2f32(<2 x float> [[VRECPE_V_I]])
  // LLVM: ret <2 x float> [[VRECPE_V1_I]]
  return vrecpe_f32(a);
}

// LLVM-LABEL: @test_vrecpeq_f32(
// CIR-LABEL: @vrecpeq_f32(
float32x4_t test_vrecpeq_f32(float32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecpe" %{{.*}} : (!cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
  // LLVM: [[VRECPEQ_V_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
  // LLVM: [[VRECPEQ_V1_I:%.*]] = call <4 x float> @llvm.aarch64.neon.frecpe.v4f32(<4 x float> [[VRECPEQ_V_I]])
  // LLVM: ret <4 x float> [[VRECPEQ_V1_I]]
  return vrecpeq_f32(a);
}

// LLVM-LABEL: @test_vrecpeq_f64(
// CIR-LABEL: @vrecpeq_f64(
float64x2_t test_vrecpeq_f64(float64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frecpe" %{{.*}} : (!cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
  // LLVM: [[VRECPEQ_V_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
  // LLVM: [[VRECPEQ_V1_I:%.*]] = call <2 x double> @llvm.aarch64.neon.frecpe.v2f64(<2 x double> [[VRECPEQ_V_I]])
  // LLVM: ret <2 x double> [[VRECPEQ_V1_I]]
  return vrecpeq_f64(a);
}

// LLVM-LABEL: @test_vrecpe_u32(
// CIR-LABEL: @vrecpe_u32(
uint32x2_t test_vrecpe_u32(uint32x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urecpe" %{{.*}} : (!cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[VRECPE_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VRECPE_V1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.urecpe.v2i32(<2 x i32> [[VRECPE_V_I]])
  // LLVM: ret <2 x i32> [[VRECPE_V1_I]]
  return vrecpe_u32(a);
}

// LLVM-LABEL: @test_vrecpeq_u32(
// CIR-LABEL: @vrecpeq_u32(
uint32x4_t test_vrecpeq_u32(uint32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urecpe" %{{.*}} : (!cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VRECPEQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VRECPEQ_V1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.urecpe.v4i32(<4 x i32> [[VRECPEQ_V_I]])
  // LLVM: ret <4 x i32> [[VRECPEQ_V1_I]]
  return vrecpeq_u32(a);
}

//===------------------------------------------------------===//
// 2.1.1.10.2 Reciprocal square-root estimate
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#reciprocal-square-root-estimate
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vrsqrts_f32(
// CIR-LABEL: @vrsqrts_f32(
float32x2_t test_vrsqrts_f32(float32x2_t v1, float32x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrts" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x float> {{.*}} [[V1:%.*]], <2 x float> {{.*}} [[V2:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x float> [[V1]] to <2 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x float> [[V2]] to <2 x i32>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
  // LLVM: [[VRSQRTS_V_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
  // LLVM: [[VRSQRTS_V1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
  // LLVM: [[VRSQRTS_V2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.frsqrts.v2f32(<2 x float> [[VRSQRTS_V_I]], <2 x float> [[VRSQRTS_V1_I]])
  // LLVM: [[VRSQRTS_V3_I:%.*]] = bitcast <2 x float> [[VRSQRTS_V2_I]] to <8 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <8 x i8> [[VRSQRTS_V3_I]] to <2 x i32>
  // LLVM: [[TMP5:%.*]] = bitcast <2 x i32> [[TMP4]] to <2 x float>
  // LLVM: ret <2 x float> [[TMP5]]
  return vrsqrts_f32(v1, v2);
}

// LLVM-LABEL: @test_vrsqrtsq_f32(
// CIR-LABEL: @vrsqrtsq_f32(
float32x4_t test_vrsqrtsq_f32(float32x4_t v1, float32x4_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrts" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x float> {{.*}} [[V1:%.*]], <4 x float> {{.*}} [[V2:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x float> [[V1]] to <4 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x float> [[V2]] to <4 x i32>
  // LLVM: [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
  // LLVM: [[VRSQRTSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
  // LLVM: [[VRSQRTSQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
  // LLVM: [[VRSQRTSQ_V2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.frsqrts.v4f32(<4 x float> [[VRSQRTSQ_V_I]], <4 x float> [[VRSQRTSQ_V1_I]])
  // LLVM: [[VRSQRTSQ_V3_I:%.*]] = bitcast <4 x float> [[VRSQRTSQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <16 x i8> [[VRSQRTSQ_V3_I]] to <4 x i32>
  // LLVM: [[TMP5:%.*]] = bitcast <4 x i32> [[TMP4]] to <4 x float>
  // LLVM: ret <4 x float> [[TMP5]]
  return vrsqrtsq_f32(v1, v2);
}

// LLVM-LABEL: @test_vrsqrtsq_f64(
// CIR-LABEL: @vrsqrtsq_f64(
float64x2_t test_vrsqrtsq_f64(float64x2_t v1, float64x2_t v2) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrts" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x double> {{.*}} [[V1:%.*]], <2 x double> {{.*}} [[V2:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x double> [[V1]] to <2 x i64>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x double> [[V2]] to <2 x i64>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
  // LLVM: [[VRSQRTSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
  // LLVM: [[VRSQRTSQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
  // LLVM: [[VRSQRTSQ_V2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.frsqrts.v2f64(<2 x double> [[VRSQRTSQ_V_I]], <2 x double> [[VRSQRTSQ_V1_I]])
  // LLVM: [[VRSQRTSQ_V3_I:%.*]] = bitcast <2 x double> [[VRSQRTSQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <16 x i8> [[VRSQRTSQ_V3_I]] to <2 x i64>
  // LLVM: [[TMP5:%.*]] = bitcast <2 x i64> [[TMP4]] to <2 x double>
  // LLVM: ret <2 x double> [[TMP5]]
  return vrsqrtsq_f64(v1, v2);
}

// LLVM-LABEL: @test_vrsqrtss_f32(
// CIR-LABEL: @vrsqrtss_f32(
float32_t test_vrsqrtss_f32(float32_t a, float32_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrts" %{{.*}}, %{{.*}} : (!cir.float, !cir.float) -> !cir.float

  // LLVM-SAME: float {{.*}} [[A:%.*]], float {{.*}} [[B:%.*]])
  // LLVM: [[VRSQRTSS_F32_I:%.*]] = call float @llvm.aarch64.neon.frsqrts.f32(float [[A]], float [[B]])
  // LLVM: ret float [[VRSQRTSS_F32_I]]
  return vrsqrtss_f32(a, b);
}

// LLVM-LABEL: @test_vrsqrtsd_f64(
// CIR-LABEL: @vrsqrtsd_f64(
float64_t test_vrsqrtsd_f64(float64_t a, float64_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrts" %{{.*}}, %{{.*}} : (!cir.double, !cir.double) -> !cir.double

  // LLVM-SAME: double {{.*}} [[A:%.*]], double {{.*}} [[B:%.*]])
  // LLVM: [[VRSQRTSD_F64_I:%.*]] = call double @llvm.aarch64.neon.frsqrts.f64(double [[A]], double [[B]])
  // LLVM: ret double [[VRSQRTSD_F64_I]]
  return vrsqrtsd_f64(a, b);
}

// LLVM-LABEL: @test_vrsqrte_u32(
// CIR-LABEL: @vrsqrte_u32(
uint32x2_t test_vrsqrte_u32(uint32x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.ursqrte" %{{.*}} : (!cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[VRSQRTE_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VRSQRTE_V1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.ursqrte.v2i32(<2 x i32> [[VRSQRTE_V_I]])
  // LLVM: ret <2 x i32> [[VRSQRTE_V1_I]]
  return vrsqrte_u32(a);
}

// LLVM-LABEL: @test_vrsqrteq_u32(
// CIR-LABEL: @vrsqrteq_u32(
uint32x4_t test_vrsqrteq_u32(uint32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.ursqrte" %{{.*}} : (!cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VRSQRTEQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VRSQRTEQ_V1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.ursqrte.v4i32(<4 x i32> [[VRSQRTEQ_V_I]])
  // LLVM: ret <4 x i32> [[VRSQRTEQ_V1_I]]
  return vrsqrteq_u32(a);
}

// LLVM-LABEL: @test_vrsqrtes_f32(
// CIR-LABEL: @vrsqrtes_f32(
float32_t test_vrsqrtes_f32(float32_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrte" %{{.*}} : (!cir.float) -> !cir.float

  // LLVM-SAME: float {{.*}} [[A:%.*]])
  // LLVM: [[VRSQRTES_F32_I:%.*]] = call float @llvm.aarch64.neon.frsqrte.f32(float [[A]])
  // LLVM: ret float [[VRSQRTES_F32_I]]
  return vrsqrtes_f32(a);
}

// LLVM-LABEL: @test_vrsqrted_f64(
// CIR-LABEL: @vrsqrted_f64(
float64_t test_vrsqrted_f64(float64_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrte" %{{.*}} : (!cir.double) -> !cir.double

  // LLVM-SAME: double {{.*}} [[A:%.*]])
  // LLVM: [[VRSQRTED_F64_I:%.*]] = call double @llvm.aarch64.neon.frsqrte.f64(double [[A]])
  // LLVM: ret double [[VRSQRTED_F64_I]]
  return vrsqrted_f64(a);
}

// LLVM-LABEL: @test_vrsqrte_f64(
// CIR-LABEL: @vrsqrte_f64(
float64x1_t test_vrsqrte_f64(float64x1_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrte" %{{.*}} : (!cir.vector<1 x !cir.double>) -> !cir.vector<1 x !cir.double>

  // LLVM-SAME: <1 x double> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
  // LLVM: [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
  // LLVM: [[VRSQRTE_V_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x double>
  // LLVM: [[VRSQRTE_V1_I:%.*]] = call <1 x double> @llvm.aarch64.neon.frsqrte.v1f64(<1 x double> [[VRSQRTE_V_I]])
  // LLVM: ret <1 x double> [[VRSQRTE_V1_I]]
  return vrsqrte_f64(a);
}

// LLVM-LABEL: @test_vrsqrts_f64(
// CIR-LABEL: @vrsqrts_f64(
float64x1_t test_vrsqrts_f64(float64x1_t a, float64x1_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrts" %{{.*}}, %{{.*}} : (!cir.vector<1 x !cir.double>, !cir.vector<1 x !cir.double>) -> !cir.vector<1 x !cir.double>

  // LLVM-SAME: <1 x double> {{.*}} [[A:%.*]], <1 x double> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x double> [[A]] to i64
  // LLVM: [[__P0_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP0]], i64 0
  // LLVM: [[TMP1:%.*]] = bitcast <1 x double> [[B]] to i64
  // LLVM: [[__P1_ADDR_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP1]], i64 0
  // LLVM: [[TMP2:%.*]] = bitcast <1 x i64> [[__P0_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <1 x i64> [[__P1_ADDR_I_SROA_0_0_VEC_INSERT]] to <8 x i8>
  // LLVM: [[VRSQRTS_V_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <1 x double>
  // LLVM: [[VRSQRTS_V1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <1 x double>
  // LLVM: [[VRSQRTS_V2_I:%.*]] = call <1 x double> @llvm.aarch64.neon.frsqrts.v1f64(<1 x double> [[VRSQRTS_V_I]], <1 x double> [[VRSQRTS_V1_I]])
  // LLVM: [[VRSQRTS_V3_I:%.*]] = bitcast <1 x double> [[VRSQRTS_V2_I]] to <8 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <8 x i8> [[VRSQRTS_V3_I]] to i64
  // LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP4]], i64 0
  // LLVM: [[TMP5:%.*]] = bitcast <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]] to <1 x double>
  // LLVM: ret <1 x double> [[TMP5]]
  return vrsqrts_f64(a, b);
}

// LLVM-LABEL: @test_vrsqrte_f32(
// CIR-LABEL: @vrsqrte_f32(
float32x2_t test_vrsqrte_f32(float32x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrte" %{{.*}} : (!cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
  // LLVM: [[VRSQRTE_V_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x float>
  // LLVM: [[VRSQRTE_V1_I:%.*]] = call <2 x float> @llvm.aarch64.neon.frsqrte.v2f32(<2 x float> [[VRSQRTE_V_I]])
  // LLVM: ret <2 x float> [[VRSQRTE_V1_I]]
  return vrsqrte_f32(a);
}

// LLVM-LABEL: @test_vrsqrteq_f32(
// CIR-LABEL: @vrsqrteq_f32(
float32x4_t test_vrsqrteq_f32(float32x4_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrte" %{{.*}} : (!cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x float> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
  // LLVM: [[VRSQRTEQ_V_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x float>
  // LLVM: [[VRSQRTEQ_V1_I:%.*]] = call <4 x float> @llvm.aarch64.neon.frsqrte.v4f32(<4 x float> [[VRSQRTEQ_V_I]])
  // LLVM: ret <4 x float> [[VRSQRTEQ_V1_I]]
  return vrsqrteq_f32(a);
}

// LLVM-LABEL: @test_vrsqrteq_f64(
// CIR-LABEL: @vrsqrteq_f64(
float64x2_t test_vrsqrteq_f64(float64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrte" %{{.*}} : (!cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
  // LLVM: [[VRSQRTEQ_V_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x double>
  // LLVM: [[VRSQRTEQ_V1_I:%.*]] = call <2 x double> @llvm.aarch64.neon.frsqrte.v2f64(<2 x double> [[VRSQRTEQ_V_I]])
  // LLVM: ret <2 x double> [[VRSQRTEQ_V1_I]]
  return vrsqrteq_f64(a);
}

//===------------------------------------------------------===//
// 2.1.1.12.1 Pairwise addition
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#pairwise-addition
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vpadd_s8(
// CIR-LABEL: @vpadd_s8(
int8x8_t test_vpadd_s8(int8x8_t a, int8x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VPADD_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.addp.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VPADD_V_I]]
  return vpadd_s8(a, b);
}

// LLVM-LABEL: @test_vpadd_s16(
// CIR-LABEL: @vpadd_s16(
int16x4_t test_vpadd_s16(int16x4_t a, int16x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[VPADD_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VPADD_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VPADD_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.addp.v4i16(<4 x i16> [[VPADD_V_I]], <4 x i16> [[VPADD_V1_I]])
  // LLVM: [[VPADD_V3_I:%.*]] = bitcast <4 x i16> [[VPADD_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VPADD_V3_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vpadd_s16(a, b);
}

// LLVM-LABEL: @test_vpadd_s32(
// CIR-LABEL: @vpadd_s32(
int32x2_t test_vpadd_s32(int32x2_t a, int32x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[VPADD_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VPADD_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VPADD_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.addp.v2i32(<2 x i32> [[VPADD_V_I]], <2 x i32> [[VPADD_V1_I]])
  // LLVM: [[VPADD_V3_I:%.*]] = bitcast <2 x i32> [[VPADD_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VPADD_V3_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vpadd_s32(a, b);
}

// LLVM-LABEL: @test_vpadd_u8(
// CIR-LABEL: @vpadd_u8(
uint8x8_t test_vpadd_u8(uint8x8_t a, uint8x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VPADD_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.addp.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VPADD_V_I]]
  return vpadd_u8(a, b);
}

// LLVM-LABEL: @test_vpadd_u16(
// CIR-LABEL: @vpadd_u16(
uint16x4_t test_vpadd_u16(uint16x4_t a, uint16x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[VPADD_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VPADD_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VPADD_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.addp.v4i16(<4 x i16> [[VPADD_V_I]], <4 x i16> [[VPADD_V1_I]])
  // LLVM: [[VPADD_V3_I:%.*]] = bitcast <4 x i16> [[VPADD_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VPADD_V3_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vpadd_u16(a, b);
}

// LLVM-LABEL: @test_vpadd_u32(
// CIR-LABEL: @vpadd_u32(
uint32x2_t test_vpadd_u32(uint32x2_t a, uint32x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[VPADD_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VPADD_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VPADD_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.addp.v2i32(<2 x i32> [[VPADD_V_I]], <2 x i32> [[VPADD_V1_I]])
  // LLVM: [[VPADD_V3_I:%.*]] = bitcast <2 x i32> [[VPADD_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VPADD_V3_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vpadd_u32(a, b);
}

// LLVM-LABEL: @test_vpadd_f32(
// CIR-LABEL: @vpadd_f32(
float32x2_t test_vpadd_f32(float32x2_t a, float32x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.faddp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.float>, !cir.vector<2 x !cir.float>) -> !cir.vector<2 x !cir.float>

  // LLVM-SAME: <2 x float> {{.*}} [[A:%.*]], <2 x float> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x float> [[A]] to <2 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x float> [[B]] to <2 x i32>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i32> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <2 x i32> [[TMP1]] to <8 x i8>
  // LLVM: [[VPADD_V_I:%.*]] = bitcast <8 x i8> [[TMP2]] to <2 x float>
  // LLVM: [[VPADD_V1_I:%.*]] = bitcast <8 x i8> [[TMP3]] to <2 x float>
  // LLVM: [[VPADD_V2_I:%.*]] = call <2 x float> @llvm.aarch64.neon.faddp.v2f32(<2 x float> [[VPADD_V_I]], <2 x float> [[VPADD_V1_I]])
  // LLVM: [[VPADD_V3_I:%.*]] = bitcast <2 x float> [[VPADD_V2_I]] to <8 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <8 x i8> [[VPADD_V3_I]] to <2 x i32>
  // LLVM: [[TMP5:%.*]] = bitcast <2 x i32> [[TMP4]] to <2 x float>
  // LLVM: ret <2 x float> [[TMP5]]
  return vpadd_f32(a, b);
}

// LLVM-LABEL: @test_vpaddq_s8(
// CIR-LABEL: @vpaddq_s8(
int8x16_t test_vpaddq_s8(int8x16_t a, int8x16_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VPADDQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.addp.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VPADDQ_V_I]]
  return vpaddq_s8(a, b);
}

// LLVM-LABEL: @test_vpaddq_s16(
// CIR-LABEL: @vpaddq_s16(
int16x8_t test_vpaddq_s16(int16x8_t a, int16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VPADDQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VPADDQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VPADDQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.addp.v8i16(<8 x i16> [[VPADDQ_V_I]], <8 x i16> [[VPADDQ_V1_I]])
  // LLVM: [[VPADDQ_V3_I:%.*]] = bitcast <8 x i16> [[VPADDQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VPADDQ_V3_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vpaddq_s16(a, b);
}

// LLVM-LABEL: @test_vpaddq_s32(
// CIR-LABEL: @vpaddq_s32(
int32x4_t test_vpaddq_s32(int32x4_t a, int32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VPADDQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VPADDQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VPADDQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.addp.v4i32(<4 x i32> [[VPADDQ_V_I]], <4 x i32> [[VPADDQ_V1_I]])
  // LLVM: [[VPADDQ_V3_I:%.*]] = bitcast <4 x i32> [[VPADDQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VPADDQ_V3_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vpaddq_s32(a, b);
}

// LLVM-LABEL: @test_vpaddq_u8(
// CIR-LABEL: @vpaddq_u8(
uint8x16_t test_vpaddq_u8(uint8x16_t a, uint8x16_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VPADDQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.addp.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VPADDQ_V_I]]
  return vpaddq_u8(a, b);
}

// LLVM-LABEL: @test_vpaddq_u16(
// CIR-LABEL: @vpaddq_u16(
uint16x8_t test_vpaddq_u16(uint16x8_t a, uint16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VPADDQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VPADDQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VPADDQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.addp.v8i16(<8 x i16> [[VPADDQ_V_I]], <8 x i16> [[VPADDQ_V1_I]])
  // LLVM: [[VPADDQ_V3_I:%.*]] = bitcast <8 x i16> [[VPADDQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VPADDQ_V3_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vpaddq_u16(a, b);
}

// LLVM-LABEL: @test_vpaddq_u32(
// CIR-LABEL: @vpaddq_u32(
uint32x4_t test_vpaddq_u32(uint32x4_t a, uint32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VPADDQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VPADDQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VPADDQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.addp.v4i32(<4 x i32> [[VPADDQ_V_I]], <4 x i32> [[VPADDQ_V1_I]])
  // LLVM: [[VPADDQ_V3_I:%.*]] = bitcast <4 x i32> [[VPADDQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VPADDQ_V3_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vpaddq_u32(a, b);
}

// LLVM-LABEL: @test_vpaddq_f32(
// CIR-LABEL: @vpaddq_f32(
float32x4_t test_vpaddq_f32(float32x4_t a, float32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.faddp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.float>, !cir.vector<4 x !cir.float>) -> !cir.vector<4 x !cir.float>

  // LLVM-SAME: <4 x float> {{.*}} [[A:%.*]], <4 x float> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x float> [[A]] to <4 x i32>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x float> [[B]] to <4 x i32>
  // LLVM: [[TMP2:%.*]] = bitcast <4 x i32> [[TMP0]] to <16 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <4 x i32> [[TMP1]] to <16 x i8>
  // LLVM: [[VPADDQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <4 x float>
  // LLVM: [[VPADDQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <4 x float>
  // LLVM: [[VPADDQ_V2_I:%.*]] = call <4 x float> @llvm.aarch64.neon.faddp.v4f32(<4 x float> [[VPADDQ_V_I]], <4 x float> [[VPADDQ_V1_I]])
  // LLVM: [[VPADDQ_V3_I:%.*]] = bitcast <4 x float> [[VPADDQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <16 x i8> [[VPADDQ_V3_I]] to <4 x i32>
  // LLVM: [[TMP5:%.*]] = bitcast <4 x i32> [[TMP4]] to <4 x float>
  // LLVM: ret <4 x float> [[TMP5]]
  return vpaddq_f32(a, b);
}

// LLVM-LABEL: @test_vpaddq_f64(
// CIR-LABEL: @vpaddq_f64(
float64x2_t test_vpaddq_f64(float64x2_t a, float64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.faddp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !cir.double>, !cir.vector<2 x !cir.double>) -> !cir.vector<2 x !cir.double>

  // LLVM-SAME: <2 x double> {{.*}} [[A:%.*]], <2 x double> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x double> [[A]] to <2 x i64>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x double> [[B]] to <2 x i64>
  // LLVM: [[TMP2:%.*]] = bitcast <2 x i64> [[TMP0]] to <16 x i8>
  // LLVM: [[TMP3:%.*]] = bitcast <2 x i64> [[TMP1]] to <16 x i8>
  // LLVM: [[VPADDQ_V_I:%.*]] = bitcast <16 x i8> [[TMP2]] to <2 x double>
  // LLVM: [[VPADDQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP3]] to <2 x double>
  // LLVM: [[VPADDQ_V2_I:%.*]] = call <2 x double> @llvm.aarch64.neon.faddp.v2f64(<2 x double> [[VPADDQ_V_I]], <2 x double> [[VPADDQ_V1_I]])
  // LLVM: [[VPADDQ_V3_I:%.*]] = bitcast <2 x double> [[VPADDQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP4:%.*]] = bitcast <16 x i8> [[VPADDQ_V3_I]] to <2 x i64>
  // LLVM: [[TMP5:%.*]] = bitcast <2 x i64> [[TMP4]] to <2 x double>
  // LLVM: ret <2 x double> [[TMP5]]
  return vpaddq_f64(a, b);
}

// LLVM-LABEL: @test_vpaddd_s64(
// CIR-LABEL: @vpaddd_s64(
int64_t test_vpaddd_s64(int64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<2 x !s64i>) -> !s64i

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[VPADDD_S64_I:%.*]] = call i64 @llvm.vector.reduce.add.v2i64(<2 x i64> [[A]])
  // LLVM: ret i64 [[VPADDD_S64_I]]
  return vpaddd_s64(a);
}

// LLVM-LABEL: @test_vpadds_f32(
// CIR-LABEL: @vpadds_f32(
float32_t test_vpadds_f32(float32x2_t a) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<2 x !cir.float>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<2 x !cir.float>
  // CIR: cir.fadd %{{.*}}, %{{.*}} : !cir.float

  // LLVM-SAME: <2 x float> {{.*}} [[A:%.*]])
  // LLVM: [[LANE0_I:%.*]] = extractelement <2 x float> [[A]], i64 0
  // LLVM: [[LANE1_I:%.*]] = extractelement <2 x float> [[A]], i64 1
  // LLVM: [[VPADDD_I:%.*]] = fadd float [[LANE0_I]], [[LANE1_I]]
  // LLVM: ret float [[VPADDD_I]]
  return vpadds_f32(a);
}

// LLVM-LABEL: @test_vpaddd_f64(
// CIR-LABEL: @vpaddd_f64(
float64_t test_vpaddd_f64(float64x2_t a) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<2 x !cir.double>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<2 x !cir.double>
  // CIR: cir.fadd %{{.*}}, %{{.*}} : !cir.double

  // LLVM-SAME: <2 x double> {{.*}} [[A:%.*]])
  // LLVM: [[LANE0_I:%.*]] = extractelement <2 x double> [[A]], i64 0
  // LLVM: [[LANE1_I:%.*]] = extractelement <2 x double> [[A]], i64 1
  // LLVM: [[VPADDD_I:%.*]] = fadd double [[LANE0_I]], [[LANE1_I]]
  // LLVM: ret double [[VPADDD_I]]
  return vpaddd_f64(a);
}

// LLVM-LABEL: @test_vpaddq_s64(
// CIR-LABEL: @vpaddq_s64(
int64x2_t test_vpaddq_s64(int64x2_t a, int64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VPADDQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VPADDQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
  // LLVM: [[VPADDQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.addp.v2i64(<2 x i64> [[VPADDQ_V_I]], <2 x i64> [[VPADDQ_V1_I]])
  // LLVM: [[VPADDQ_V3_I:%.*]] = bitcast <2 x i64> [[VPADDQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VPADDQ_V3_I]] to <2 x i64>
  // LLVM: ret <2 x i64> [[TMP2]]
  return vpaddq_s64(a, b);
}

// LLVM-LABEL: @test_vpaddq_u64(
// CIR-LABEL: @vpaddq_u64(
uint64x2_t test_vpaddq_u64(uint64x2_t a, uint64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.addp" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u64i>, !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VPADDQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VPADDQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
  // LLVM: [[VPADDQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.addp.v2i64(<2 x i64> [[VPADDQ_V_I]], <2 x i64> [[VPADDQ_V1_I]])
  // LLVM: [[VPADDQ_V3_I:%.*]] = bitcast <2 x i64> [[VPADDQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VPADDQ_V3_I]] to <2 x i64>
  // LLVM: ret <2 x i64> [[TMP2]]
  return vpaddq_u64(a, b);
}

// LLVM-LABEL: @test_vpaddd_u64(
// CIR-LABEL: @vpaddd_u64(
uint64_t test_vpaddd_u64(uint64x2_t a) {
  // CIR: cir.call_llvm_intrinsic "vector.reduce.add" %{{.*}} : (!cir.vector<2 x !u64i>) -> !u64i

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[VPADDD_U64_I:%.*]] = call i64 @llvm.vector.reduce.add.v2i64(<2 x i64> [[A]])
  // LLVM: ret i64 [[VPADDD_U64_I]]
  return vpaddd_u64(a);
}

//===------------------------------------------------------===//
// 2.1.3.1.3 Vector rounding shift left
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-rounding-shift-left
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vrshl_s8(
// CIR-LABEL: @vrshl_s8(
int8x8_t test_vrshl_s8(int8x8_t a, int8x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VRSHL_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.srshl.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VRSHL_V_I]]
  return vrshl_s8(a, b);
}

// LLVM-LABEL: @test_vrshl_s16(
// CIR-LABEL: @vrshl_s16(
int16x4_t test_vrshl_s16(int16x4_t a, int16x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[VRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VRSHL_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.srshl.v4i16(<4 x i16> [[VRSHL_V_I]], <4 x i16> [[VRSHL_V1_I]])
  // LLVM: [[VRSHL_V3_I:%.*]] = bitcast <4 x i16> [[VRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VRSHL_V3_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vrshl_s16(a, b);
}

// LLVM-LABEL: @test_vrshl_s32(
// CIR-LABEL: @vrshl_s32(
int32x2_t test_vrshl_s32(int32x2_t a, int32x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[VRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VRSHL_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.srshl.v2i32(<2 x i32> [[VRSHL_V_I]], <2 x i32> [[VRSHL_V1_I]])
  // LLVM: [[VRSHL_V3_I:%.*]] = bitcast <2 x i32> [[VRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VRSHL_V3_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vrshl_s32(a, b);
}

// LLVM-LABEL: @test_vrshl_s64(
// CIR-LABEL: @vrshl_s64(
int64x1_t test_vrshl_s64(int64x1_t a, int64x1_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, %{{.*}} : (!cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
  // LLVM: [[VRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
  // LLVM: [[VRSHL_V2_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.srshl.v1i64(<1 x i64> [[VRSHL_V_I]], <1 x i64> [[VRSHL_V1_I]])
  // LLVM: [[VRSHL_V3_I:%.*]] = bitcast <1 x i64> [[VRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VRSHL_V3_I]] to i64
  // LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP2]], i64 0
  // LLVM: ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vrshl_s64(a, b);
}

// LLVM-LABEL: @test_vrshl_u8(
// CIR-LABEL: @vrshl_u8(
uint8x8_t test_vrshl_u8(uint8x8_t a, int8x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VRSHL_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.urshl.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VRSHL_V_I]]
  return vrshl_u8(a, b);
}

// LLVM-LABEL: @test_vrshl_u16(
// CIR-LABEL: @vrshl_u16(
uint16x4_t test_vrshl_u16(uint16x4_t a, int16x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[VRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VRSHL_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.urshl.v4i16(<4 x i16> [[VRSHL_V_I]], <4 x i16> [[VRSHL_V1_I]])
  // LLVM: [[VRSHL_V3_I:%.*]] = bitcast <4 x i16> [[VRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VRSHL_V3_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vrshl_u16(a, b);
}

// LLVM-LABEL: @test_vrshl_u32(
// CIR-LABEL: @vrshl_u32(
uint32x2_t test_vrshl_u32(uint32x2_t a, int32x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[VRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VRSHL_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.urshl.v2i32(<2 x i32> [[VRSHL_V_I]], <2 x i32> [[VRSHL_V1_I]])
  // LLVM: [[VRSHL_V3_I:%.*]] = bitcast <2 x i32> [[VRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VRSHL_V3_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vrshl_u32(a, b);
}

// LLVM-LABEL: @test_vrshl_u64(
// CIR-LABEL: @vrshl_u64(
uint64x1_t test_vrshl_u64(uint64x1_t a, int64x1_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, %{{.*}} : (!cir.vector<1 x !u64i>, !cir.vector<1 x !u64i>) -> !cir.vector<1 x !u64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
  // LLVM: [[VRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
  // LLVM: [[VRSHL_V2_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.urshl.v1i64(<1 x i64> [[VRSHL_V_I]], <1 x i64> [[VRSHL_V1_I]])
  // LLVM: [[VRSHL_V3_I:%.*]] = bitcast <1 x i64> [[VRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VRSHL_V3_I]] to i64
  // LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP2]], i64 0
  // LLVM: ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vrshl_u64(a, b);
}

// LLVM-LABEL: @test_vrshlq_s8(
// CIR-LABEL: @vrshlq_s8(
int8x16_t test_vrshlq_s8(int8x16_t a, int8x16_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VRSHLQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.srshl.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VRSHLQ_V_I]]
  return vrshlq_s8(a, b);
}

// LLVM-LABEL: @test_vrshlq_s16(
// CIR-LABEL: @vrshlq_s16(
int16x8_t test_vrshlq_s16(int16x8_t a, int16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VRSHLQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.srshl.v8i16(<8 x i16> [[VRSHLQ_V_I]], <8 x i16> [[VRSHLQ_V1_I]])
  // LLVM: [[VRSHLQ_V3_I:%.*]] = bitcast <8 x i16> [[VRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VRSHLQ_V3_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vrshlq_s16(a, b);
}

// LLVM-LABEL: @test_vrshlq_s32(
// CIR-LABEL: @vrshlq_s32(
int32x4_t test_vrshlq_s32(int32x4_t a, int32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VRSHLQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.srshl.v4i32(<4 x i32> [[VRSHLQ_V_I]], <4 x i32> [[VRSHLQ_V1_I]])
  // LLVM: [[VRSHLQ_V3_I:%.*]] = bitcast <4 x i32> [[VRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VRSHLQ_V3_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vrshlq_s32(a, b);
}

// LLVM-LABEL: @test_vrshlq_s64(
// CIR-LABEL: @vrshlq_s64(
int64x2_t test_vrshlq_s64(int64x2_t a, int64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
  // LLVM: [[VRSHLQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.srshl.v2i64(<2 x i64> [[VRSHLQ_V_I]], <2 x i64> [[VRSHLQ_V1_I]])
  // LLVM: [[VRSHLQ_V3_I:%.*]] = bitcast <2 x i64> [[VRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VRSHLQ_V3_I]] to <2 x i64>
  // LLVM: ret <2 x i64> [[TMP2]]
  return vrshlq_s64(a, b);
}

// LLVM-LABEL: @test_vrshlq_u8(
// CIR-LABEL: @vrshlq_u8(
uint8x16_t test_vrshlq_u8(uint8x16_t a, int8x16_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VRSHLQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.urshl.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VRSHLQ_V_I]]
  return vrshlq_u8(a, b);
}

// LLVM-LABEL: @test_vrshlq_u16(
// CIR-LABEL: @vrshlq_u16(
uint16x8_t test_vrshlq_u16(uint16x8_t a, int16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VRSHLQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.urshl.v8i16(<8 x i16> [[VRSHLQ_V_I]], <8 x i16> [[VRSHLQ_V1_I]])
  // LLVM: [[VRSHLQ_V3_I:%.*]] = bitcast <8 x i16> [[VRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VRSHLQ_V3_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vrshlq_u16(a, b);
}

// LLVM-LABEL: @test_vrshlq_u32(
// CIR-LABEL: @vrshlq_u32(
uint32x4_t test_vrshlq_u32(uint32x4_t a, int32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VRSHLQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.urshl.v4i32(<4 x i32> [[VRSHLQ_V_I]], <4 x i32> [[VRSHLQ_V1_I]])
  // LLVM: [[VRSHLQ_V3_I:%.*]] = bitcast <4 x i32> [[VRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VRSHLQ_V3_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vrshlq_u32(a, b);
}

// LLVM-LABEL: @test_vrshlq_u64(
// CIR-LABEL: @vrshlq_u64(
uint64x2_t test_vrshlq_u64(uint64x2_t a, int64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u64i>, !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
  // LLVM: [[VRSHLQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.urshl.v2i64(<2 x i64> [[VRSHLQ_V_I]], <2 x i64> [[VRSHLQ_V1_I]])
  // LLVM: [[VRSHLQ_V3_I:%.*]] = bitcast <2 x i64> [[VRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VRSHLQ_V3_I]] to <2 x i64>
  // LLVM: ret <2 x i64> [[TMP2]]
  return vrshlq_u64(a, b);
}

// LLVM-LABEL: @test_vrshld_s64(
// CIR-LABEL: @vrshld_s64(
int64_t test_vrshld_s64(int64_t a, int64_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.srshl" %{{.*}}, %{{.*}} : (!s64i, !s64i) -> !s64i

  // LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]])
  // LLVM: [[VRSHLD_S64_I:%.*]] = call i64 @llvm.aarch64.neon.srshl.i64(i64 [[A]], i64 [[B]])
  // LLVM: ret i64 [[VRSHLD_S64_I]]
  return vrshld_s64(a, b);
}

// LLVM-LABEL: @test_vrshld_u64(
// CIR-LABEL: @vrshld_u64(
uint64_t test_vrshld_u64(uint64_t a, int64_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.urshl" %{{.*}}, %{{.*}} : (!u64i, !s64i) -> !u64i

  // LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]])
  // LLVM: [[VRSHLD_U64_I:%.*]] = call i64 @llvm.aarch64.neon.urshl.i64(i64 [[A]], i64 [[B]])
  // LLVM: ret i64 [[VRSHLD_U64_I]]
  return vrshld_u64(a, b);
}

//===------------------------------------------------------===//
// 2.1.3.1.4 Vector saturating rounding shift left
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#vector-saturating-rounding-shift-left
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vqrshl_s8(
// CIR-LABEL: @vqrshl_s8(
int8x8_t test_vqrshl_s8(int8x8_t a, int8x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VQRSHL_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqrshl.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VQRSHL_V_I]]
  return vqrshl_s8(a, b);
}

// LLVM-LABEL: @test_vqrshl_s16(
// CIR-LABEL: @vqrshl_s16(
int16x4_t test_vqrshl_s16(int16x4_t a, int16x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[VQRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQRSHL_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrshl.v4i16(<4 x i16> [[VQRSHL_V_I]], <4 x i16> [[VQRSHL_V1_I]])
  // LLVM: [[VQRSHL_V3_I:%.*]] = bitcast <4 x i16> [[VQRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRSHL_V3_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vqrshl_s16(a, b);
}

// LLVM-LABEL: @test_vqrshl_s32(
// CIR-LABEL: @vqrshl_s32(
int32x2_t test_vqrshl_s32(int32x2_t a, int32x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[VQRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQRSHL_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrshl.v2i32(<2 x i32> [[VQRSHL_V_I]], <2 x i32> [[VQRSHL_V1_I]])
  // LLVM: [[VQRSHL_V3_I:%.*]] = bitcast <2 x i32> [[VQRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRSHL_V3_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vqrshl_s32(a, b);
}

// LLVM-LABEL: @test_vqrshl_s64(
// CIR-LABEL: @vqrshl_s64(
int64x1_t test_vqrshl_s64(int64x1_t a, int64x1_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<1 x !s64i>, !cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
  // LLVM: [[VQRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VQRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
  // LLVM: [[VQRSHL_V2_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.sqrshl.v1i64(<1 x i64> [[VQRSHL_V_I]], <1 x i64> [[VQRSHL_V1_I]])
  // LLVM: [[VQRSHL_V3_I:%.*]] = bitcast <1 x i64> [[VQRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRSHL_V3_I]] to i64
  // LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP2]], i64 0
  // LLVM: ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vqrshl_s64(a, b);
}

// LLVM-LABEL: @test_vqrshl_u8(
// CIR-LABEL: @vqrshl_u8(
uint8x8_t test_vqrshl_u8(uint8x8_t a, int8x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VQRSHL_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqrshl.v8i8(<8 x i8> [[A]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VQRSHL_V_I]]
  return vqrshl_u8(a, b);
}

// LLVM-LABEL: @test_vqrshl_u16(
// CIR-LABEL: @vqrshl_u16(
uint16x4_t test_vqrshl_u16(uint16x4_t a, int16x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[B]] to <8 x i8>
  // LLVM: [[VQRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQRSHL_V2_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqrshl.v4i16(<4 x i16> [[VQRSHL_V_I]], <4 x i16> [[VQRSHL_V1_I]])
  // LLVM: [[VQRSHL_V3_I:%.*]] = bitcast <4 x i16> [[VQRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRSHL_V3_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vqrshl_u16(a, b);
}

// LLVM-LABEL: @test_vqrshl_u32(
// CIR-LABEL: @vqrshl_u32(
uint32x2_t test_vqrshl_u32(uint32x2_t a, int32x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.vector<2 x !u32i>) -> !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[B]] to <8 x i8>
  // LLVM: [[VQRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQRSHL_V2_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.uqrshl.v2i32(<2 x i32> [[VQRSHL_V_I]], <2 x i32> [[VQRSHL_V1_I]])
  // LLVM: [[VQRSHL_V3_I:%.*]] = bitcast <2 x i32> [[VQRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRSHL_V3_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vqrshl_u32(a, b);
}

// LLVM-LABEL: @test_vqrshl_u64(
// CIR-LABEL: @vqrshl_u64(
uint64x1_t test_vqrshl_u64(uint64x1_t a, int64x1_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<1 x !u64i>, !cir.vector<1 x !u64i>) -> !cir.vector<1 x !u64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]], <1 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <1 x i64> [[B]] to <8 x i8>
  // LLVM: [[VQRSHL_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VQRSHL_V1_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <1 x i64>
  // LLVM: [[VQRSHL_V2_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.uqrshl.v1i64(<1 x i64> [[VQRSHL_V_I]], <1 x i64> [[VQRSHL_V1_I]])
  // LLVM: [[VQRSHL_V3_I:%.*]] = bitcast <1 x i64> [[VQRSHL_V2_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRSHL_V3_I]] to i64
  // LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP2]], i64 0
  // LLVM: ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vqrshl_u64(a, b);
}

// LLVM-LABEL: @test_vqrshlq_s8(
// CIR-LABEL: @vqrshlq_s8(
int8x16_t test_vqrshlq_s8(int8x16_t a, int8x16_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VQRSHLQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.sqrshl.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VQRSHLQ_V_I]]
  return vqrshlq_s8(a, b);
}

// LLVM-LABEL: @test_vqrshlq_s16(
// CIR-LABEL: @vqrshlq_s16(
int16x8_t test_vqrshlq_s16(int16x8_t a, int16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VQRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQRSHLQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqrshl.v8i16(<8 x i16> [[VQRSHLQ_V_I]], <8 x i16> [[VQRSHLQ_V1_I]])
  // LLVM: [[VQRSHLQ_V3_I:%.*]] = bitcast <8 x i16> [[VQRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRSHLQ_V3_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vqrshlq_s16(a, b);
}

// LLVM-LABEL: @test_vqrshlq_s32(
// CIR-LABEL: @vqrshlq_s32(
int32x4_t test_vqrshlq_s32(int32x4_t a, int32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VQRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQRSHLQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqrshl.v4i32(<4 x i32> [[VQRSHLQ_V_I]], <4 x i32> [[VQRSHLQ_V1_I]])
  // LLVM: [[VQRSHLQ_V3_I:%.*]] = bitcast <4 x i32> [[VQRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRSHLQ_V3_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vqrshlq_s32(a, b);
}

// LLVM-LABEL: @test_vqrshlq_s64(
// CIR-LABEL: @vqrshlq_s64(
int64x2_t test_vqrshlq_s64(int64x2_t a, int64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s64i>, !cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VQRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
  // LLVM: [[VQRSHLQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.sqrshl.v2i64(<2 x i64> [[VQRSHLQ_V_I]], <2 x i64> [[VQRSHLQ_V1_I]])
  // LLVM: [[VQRSHLQ_V3_I:%.*]] = bitcast <2 x i64> [[VQRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRSHLQ_V3_I]] to <2 x i64>
  // LLVM: ret <2 x i64> [[TMP2]]
  return vqrshlq_s64(a, b);
}

// LLVM-LABEL: @test_vqrshlq_u8(
// CIR-LABEL: @vqrshlq_u8(
uint8x16_t test_vqrshlq_u8(uint8x16_t a, int8x16_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VQRSHLQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.uqrshl.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VQRSHLQ_V_I]]
  return vqrshlq_u8(a, b);
}

// LLVM-LABEL: @test_vqrshlq_u16(
// CIR-LABEL: @vqrshlq_u16(
uint16x8_t test_vqrshlq_u16(uint16x8_t a, int16x8_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.vector<8 x !u16i>) -> !cir.vector<8 x !u16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[VQRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQRSHLQ_V2_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.uqrshl.v8i16(<8 x i16> [[VQRSHLQ_V_I]], <8 x i16> [[VQRSHLQ_V1_I]])
  // LLVM: [[VQRSHLQ_V3_I:%.*]] = bitcast <8 x i16> [[VQRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRSHLQ_V3_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vqrshlq_u16(a, b);
}

// LLVM-LABEL: @test_vqrshlq_u32(
// CIR-LABEL: @vqrshlq_u32(
uint32x4_t test_vqrshlq_u32(uint32x4_t a, int32x4_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.vector<4 x !u32i>) -> !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[VQRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQRSHLQ_V2_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.uqrshl.v4i32(<4 x i32> [[VQRSHLQ_V_I]], <4 x i32> [[VQRSHLQ_V1_I]])
  // LLVM: [[VQRSHLQ_V3_I:%.*]] = bitcast <4 x i32> [[VQRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRSHLQ_V3_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vqrshlq_u32(a, b);
}

// LLVM-LABEL: @test_vqrshlq_u64(
// CIR-LABEL: @vqrshlq_u64(
uint64x2_t test_vqrshlq_u64(uint64x2_t a, int64x2_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u64i>, !cir.vector<2 x !u64i>) -> !cir.vector<2 x !u64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[VQRSHLQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQRSHLQ_V1_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <2 x i64>
  // LLVM: [[VQRSHLQ_V2_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.uqrshl.v2i64(<2 x i64> [[VQRSHLQ_V_I]], <2 x i64> [[VQRSHLQ_V1_I]])
  // LLVM: [[VQRSHLQ_V3_I:%.*]] = bitcast <2 x i64> [[VQRSHLQ_V2_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRSHLQ_V3_I]] to <2 x i64>
  // LLVM: ret <2 x i64> [[TMP2]]
  return vqrshlq_u64(a, b);
}

// LLVM-LABEL: @test_vqrshlb_s8(
// CIR-LABEL: @vqrshlb_s8(
int8_t test_vqrshlb_s8(int8_t a, int8_t b) {
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !s8i>
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !s8i>

  // LLVM-SAME: i8 {{.*}} [[A:%.*]], i8 {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <8 x i8> poison, i8 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <8 x i8> poison, i8 [[B]], i64 0
  // LLVM: [[VQRSHLB_S8_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqrshl.v8i8(<8 x i8> [[TMP0]], <8 x i8> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <8 x i8> [[VQRSHLB_S8_I]], i64 0
  // LLVM: ret i8 [[TMP2]]
  return vqrshlb_s8(a, b);
}

// LLVM-LABEL: @test_vqrshlh_s16(
// CIR-LABEL: @vqrshlh_s16(
int16_t test_vqrshlh_s16(int16_t a, int16_t b) {
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>

  // LLVM-SAME: i16 {{.*}} [[A:%.*]], i16 {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[B]], i64 0
  // LLVM: [[VQRSHLH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrshl.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQRSHLH_S16_I]], i64 0
  // LLVM: ret i16 [[TMP2]]
  return vqrshlh_s16(a, b);
}

// LLVM-LABEL: @test_vqrshls_s32(
// CIR-LABEL: @vqrshls_s32(
int32_t test_vqrshls_s32(int32_t a, int32_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!s32i, !s32i) -> !s32i

  // LLVM-SAME: i32 {{.*}} [[A:%.*]], i32 {{.*}} [[B:%.*]])
  // LLVM: [[VQRSHLS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqrshl.i32(i32 [[A]], i32 [[B]])
  // LLVM: ret i32 [[VQRSHLS_S32_I]]
  return vqrshls_s32(a, b);
}

// LLVM-LABEL: @test_vqrshld_s64(
// CIR-LABEL: @vqrshld_s64(
int64_t test_vqrshld_s64(int64_t a, int64_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrshl" %{{.*}}, %{{.*}} : (!s64i, !s64i) -> !s64i

  // LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]])
  // LLVM: [[VQRSHLD_S64_I:%.*]] = call i64 @llvm.aarch64.neon.sqrshl.i64(i64 [[A]], i64 [[B]])
  // LLVM: ret i64 [[VQRSHLD_S64_I]]
  return vqrshld_s64(a, b);
}

// LLVM-LABEL: @test_vqrshlb_u8(
// CIR-LABEL: @vqrshlb_u8(
uint8_t test_vqrshlb_u8(uint8_t a, int8_t b) {
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !u8i>
  // CIR: cir.cast integral %{{.*}} : !s8i -> !u8i
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !u8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !u8i>

  // LLVM-SAME: i8 {{.*}} [[A:%.*]], i8 {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <8 x i8> poison, i8 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <8 x i8> poison, i8 [[B]], i64 0
  // LLVM: [[VQRSHLB_U8_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.uqrshl.v8i8(<8 x i8> [[TMP0]], <8 x i8> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <8 x i8> [[VQRSHLB_U8_I]], i64 0
  // LLVM: ret i8 [[TMP2]]
  return vqrshlb_u8(a, b);
}

// LLVM-LABEL: @test_vqrshlh_u16(
// CIR-LABEL: @vqrshlh_u16(
uint16_t test_vqrshlh_u16(uint16_t a, int16_t b) {
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !u16i>
  // CIR: cir.cast integral %{{.*}} : !s16i -> !u16i
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !u16i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.vector<4 x !u16i>) -> !cir.vector<4 x !u16i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !u16i>

  // LLVM-SAME: i16 {{.*}} [[A:%.*]], i16 {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[B]], i64 0
  // LLVM: [[VQRSHLH_U16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.uqrshl.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQRSHLH_U16_I]], i64 0
  // LLVM: ret i16 [[TMP2]]
  return vqrshlh_u16(a, b);
}

// LLVM-LABEL: @test_vqrshls_u32(
// CIR-LABEL: @vqrshls_u32(
uint32_t test_vqrshls_u32(uint32_t a, int32_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!u32i, !s32i) -> !u32i

  // LLVM-SAME: i32 {{.*}} [[A:%.*]], i32 {{.*}} [[B:%.*]])
  // LLVM: [[VQRSHLS_U32_I:%.*]] = call i32 @llvm.aarch64.neon.uqrshl.i32(i32 [[A]], i32 [[B]])
  // LLVM: ret i32 [[VQRSHLS_U32_I]]
  return vqrshls_u32(a, b);
}

// LLVM-LABEL: @test_vqrshld_u64(
// CIR-LABEL: @vqrshld_u64(
uint64_t test_vqrshld_u64(uint64_t a, int64_t b) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.uqrshl" %{{.*}}, %{{.*}} : (!u64i, !s64i) -> !u64i

  // LLVM-SAME: i64 {{.*}} [[A:%.*]], i64 {{.*}} [[B:%.*]])
  // LLVM: [[VQRSHLD_U64_I:%.*]] = call i64 @llvm.aarch64.neon.uqrshl.i64(i64 [[A]], i64 [[B]])
  // LLVM: ret i64 [[VQRSHLD_U64_I]]
  return vqrshld_u64(a, b);
}

//===------------------------------------------------------===//
// 2.1.5.1 Narrow
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#narrow
//===------------------------------------------------------===//

// LLVM-LABEL: @test_vmovn_s16(
// CIR-LABEL: @vmovn_s16(
int8x8_t test_vmovn_s16(int16x8_t a) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !s16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !s16i>
  // CIR: cir.cast integral %{{.*}} : !cir.vector<8 x !s16i> -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VMOVN_I:%.*]] = trunc <8 x i16> [[TMP1]] to <8 x i8>
  // LLVM: ret <8 x i8> [[VMOVN_I]]
  return vmovn_s16(a);
}

// LLVM-LABEL: @test_vmovn_s32(
// CIR-LABEL: @vmovn_s32(
int16x4_t test_vmovn_s32(int32x4_t a) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !s32i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !s32i>
  // CIR: cir.cast integral %{{.*}} : !cir.vector<4 x !s32i> -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VMOVN_I:%.*]] = trunc <4 x i32> [[TMP1]] to <4 x i16>
  // LLVM: ret <4 x i16> [[VMOVN_I]]
  return vmovn_s32(a);
}

// LLVM-LABEL: @test_vmovn_s64(
// CIR-LABEL: @vmovn_s64(
int32x2_t test_vmovn_s64(int64x2_t a) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !s64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !s64i>
  // CIR: cir.cast integral %{{.*}} : !cir.vector<2 x !s64i> -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VMOVN_I:%.*]] = trunc <2 x i64> [[TMP1]] to <2 x i32>
  // LLVM: ret <2 x i32> [[VMOVN_I]]
  return vmovn_s64(a);
}

// LLVM-LABEL: @test_vmovn_u16(
// CIR-LABEL: @vmovn_u16(
uint8x8_t test_vmovn_u16(uint16x8_t a) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<8 x !u16i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<8 x !u16i>
  // CIR: cir.cast integral %{{.*}} : !cir.vector<8 x !u16i> -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VMOVN_I:%.*]] = trunc <8 x i16> [[TMP1]] to <8 x i8>
  // LLVM: ret <8 x i8> [[VMOVN_I]]
  return vmovn_u16(a);
}

// LLVM-LABEL: @test_vmovn_u32(
// CIR-LABEL: @vmovn_u32(
uint16x4_t test_vmovn_u32(uint32x4_t a) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<4 x !u32i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<4 x !u32i>
  // CIR: cir.cast integral %{{.*}} : !cir.vector<4 x !u32i> -> !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VMOVN_I:%.*]] = trunc <4 x i32> [[TMP1]] to <4 x i16>
  // LLVM: ret <4 x i16> [[VMOVN_I]]
  return vmovn_u32(a);
}

// LLVM-LABEL: @test_vmovn_u64(
// CIR-LABEL: @vmovn_u64(
uint32x2_t test_vmovn_u64(uint64x2_t a) {
  // CIR: cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<2 x !u64i>> -> !cir.ptr<!cir.vector<16 x !s8i>>
  // CIR: cir.cast bitcast %{{.*}} : !cir.vector<16 x !s8i> -> !cir.vector<2 x !u64i>
  // CIR: cir.cast integral %{{.*}} : !cir.vector<2 x !u64i> -> !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VMOVN_I:%.*]] = trunc <2 x i64> [[TMP1]] to <2 x i32>
  // LLVM: ret <2 x i32> [[VMOVN_I]]
  return vmovn_u64(a);
}

// LLVM-LABEL: @test_vmovn_high_s16(
// CIR-LABEL: @vmovn_high_s16(
int8x16_t test_vmovn_high_s16(int8x8_t a, int16x8_t b) {
  // CIR: cir.call @vmovn_s16(
  // CIR: cir.call @vcombine_s8(

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VMOVN_I_I:%.*]] = trunc <8 x i16> [[TMP1]] to <8 x i8>
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VMOVN_I_I]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: ret <16 x i8> [[SHUFFLE_I]]
  return vmovn_high_s16(a, b);
}

// LLVM-LABEL: @test_vmovn_high_s32(
// CIR-LABEL: @vmovn_high_s32(
int16x8_t test_vmovn_high_s32(int16x4_t a, int32x4_t b) {
  // CIR: cir.call @vmovn_s32(
  // CIR: cir.call @vcombine_s16(

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VMOVN_I_I:%.*]] = trunc <4 x i32> [[TMP1]] to <4 x i16>
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VMOVN_I_I]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM: ret <8 x i16> [[SHUFFLE_I]]
  return vmovn_high_s32(a, b);
}

// LLVM-LABEL: @test_vmovn_high_s64(
// CIR-LABEL: @vmovn_high_s64(
int32x4_t test_vmovn_high_s64(int32x2_t a, int64x2_t b) {
  // CIR: cir.call @vmovn_s64(
  // CIR: cir.call @vcombine_s32(

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VMOVN_I_I:%.*]] = trunc <2 x i64> [[TMP1]] to <2 x i32>
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VMOVN_I_I]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM: ret <4 x i32> [[SHUFFLE_I]]
  return vmovn_high_s64(a, b);
}

// LLVM-LABEL: @test_vmovn_high_u16(
// CIR-LABEL: @vmovn_high_u16(
int8x16_t test_vmovn_high_u16(int8x8_t a, int16x8_t b) {
  // CIR: cir.call @vmovn_u16(
  // CIR: cir.call @vcombine_u8(

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[B]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VMOVN_I_I:%.*]] = trunc <8 x i16> [[TMP1]] to <8 x i8>
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> [[VMOVN_I_I]], <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: ret <16 x i8> [[SHUFFLE_I]]
  return vmovn_high_u16(a, b);
}

// LLVM-LABEL: @test_vmovn_high_u32(
// CIR-LABEL: @vmovn_high_u32(
int16x8_t test_vmovn_high_u32(int16x4_t a, int32x4_t b) {
  // CIR: cir.call @vmovn_u32(
  // CIR: cir.call @vcombine_u16(

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[B]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VMOVN_I_I:%.*]] = trunc <4 x i32> [[TMP1]] to <4 x i16>
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <4 x i16> [[A]], <4 x i16> [[VMOVN_I_I]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  // LLVM: ret <8 x i16> [[SHUFFLE_I]]
  return vmovn_high_u32(a, b);
}

// LLVM-LABEL: @test_vmovn_high_u64(
// CIR-LABEL: @vmovn_high_u64(
int32x4_t test_vmovn_high_u64(int32x2_t a, int64x2_t b) {
  // CIR: cir.call @vmovn_u64(
  // CIR: cir.call @vcombine_u32(

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i64> {{.*}} [[B:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[B]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VMOVN_I_I:%.*]] = trunc <2 x i64> [[TMP1]] to <2 x i32>
  // LLVM: [[SHUFFLE_I:%.*]] = shufflevector <2 x i32> [[A]], <2 x i32> [[VMOVN_I_I]], <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  // LLVM: ret <4 x i32> [[SHUFFLE_I]]
  return vmovn_high_u64(a, b);
}

//===------------------------------------------------------===//
// 2.1.7.2 Saturating Negate
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#saturating-negate
//===------------------------------------------------------===//

// ALL-LABEL: @test_vqnegb_s8(
int8_t test_vqnegb_s8(int8_t a) {
  // CIR: cir.call @vqnegb_s8(
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<8 x !s8i>

  // LLVM-SAME: i8 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <8 x i8> poison, i8 [[A]], i64 0
  // LLVM: [[VQNEGB_S8_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqneg.v8i8(<8 x i8> [[TMP0]])
  // LLVM: [[TMP1:%.*]] = extractelement <8 x i8> [[VQNEGB_S8_I]], i64 0
  // LLVM: ret i8 [[TMP1]]
  return (int8_t)vqnegb_s8(a);
}

// ALL-LABEL: @test_vqnegh_s16(
int16_t test_vqnegh_s16(int16_t a) {
  // CIR: cir.call @vqnegh_s16(
  // CIR: cir.vec.insert %{{.*}}, %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !u64i] : !cir.vector<4 x !s16i>

  // LLVM-SAME: i16 {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[VQNEGH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqneg.v4i16(<4 x i16> [[TMP0]])
  // LLVM: [[TMP1:%.*]] = extractelement <4 x i16> [[VQNEGH_S16_I]], i64 0
  // LLVM: ret i16 [[TMP1]]
  return (int16_t)vqnegh_s16(a);
}

// ALL-LABEL: @test_vqnegs_s32(
int32_t test_vqnegs_s32(int32_t a) {
  // CIR: cir.call @vqnegs_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!s32i) -> !s32i

  // LLVM-SAME: i32 {{.*}} [[A:%.*]])
  // LLVM: [[VQNEGS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqneg.i32(i32 [[A]])
  // LLVM: ret i32 [[VQNEGS_S32_I]]
  return (int32_t)vqnegs_s32(a);
}

// ALL-LABEL: @test_vqnegd_s64(
int64_t test_vqnegd_s64(int64_t a) {
  // CIR: cir.call @vqnegd_s64(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!s64i) -> !s64i

  // LLVM-SAME: i64 {{.*}} [[A:%.*]])
  // LLVM: [[VQNEGD_S64_I:%.*]] = call i64 @llvm.aarch64.neon.sqneg.i64(i64 [[A]])
  // LLVM: ret i64 [[VQNEGD_S64_I]]
  return (int64_t)vqnegd_s64(a);
}

// ALL-LABEL: @test_vqneg_s64(
int64x1_t test_vqneg_s64(int64x1_t a) {
  // CIR: cir.call @vqneg_s64(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<1 x !s64i>) -> !cir.vector<1 x !s64i>

  // LLVM-SAME: <1 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <1 x i64> [[A]] to <8 x i8>
  // LLVM: [[VQNEG_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <1 x i64>
  // LLVM: [[VQNEG_V1_I:%.*]] = call <1 x i64> @llvm.aarch64.neon.sqneg.v1i64(<1 x i64> [[VQNEG_V_I]])
  // LLVM: [[VQNEG_V2_I:%.*]] = bitcast <1 x i64> [[VQNEG_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VQNEG_V2_I]] to i64
  // LLVM: [[REF_TMP_I_SROA_0_0_VEC_INSERT:%.*]] = insertelement <1 x i64> undef, i64 [[TMP1]], i64 0
  // LLVM: ret <1 x i64> [[REF_TMP_I_SROA_0_0_VEC_INSERT]]
  return vqneg_s64(a);
}

// ALL-LABEL: @test_vqneg_s8(
int8x8_t test_vqneg_s8(int8x8_t a) {
  // CIR: cir.call @vqneg_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VQNEG_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.sqneg.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VQNEG_V_I]]
  return vqneg_s8(a);
}

// ALL-LABEL: @test_vqnegq_s8(
int8x16_t test_vqnegq_s8(int8x16_t a) {
  // CIR: cir.call @vqnegq_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VQNEGQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.sqneg.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VQNEGQ_V_I]]
  return vqnegq_s8(a);
}

// ALL-LABEL: @test_vqneg_s16(
int16x4_t test_vqneg_s16(int16x4_t a) {
  // CIR: cir.call @vqneg_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[VQNEG_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQNEG_V1_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqneg.v4i16(<4 x i16> [[VQNEG_V_I]])
  // LLVM: [[VQNEG_V2_I:%.*]] = bitcast <4 x i16> [[VQNEG_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VQNEG_V2_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP1]]
  return vqneg_s16(a);
}

// ALL-LABEL: @test_vqnegq_s16(
int16x8_t test_vqnegq_s16(int16x8_t a) {
  // CIR: cir.call @vqnegq_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VQNEGQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQNEGQ_V1_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqneg.v8i16(<8 x i16> [[VQNEGQ_V_I]])
  // LLVM: [[VQNEGQ_V2_I:%.*]] = bitcast <8 x i16> [[VQNEGQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VQNEGQ_V2_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP1]]
  return vqnegq_s16(a);
}

// ALL-LABEL: @test_vqneg_s32(
int32x2_t test_vqneg_s32(int32x2_t a) {
  // CIR: cir.call @vqneg_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[VQNEG_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQNEG_V1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqneg.v2i32(<2 x i32> [[VQNEG_V_I]])
  // LLVM: [[VQNEG_V2_I:%.*]] = bitcast <2 x i32> [[VQNEG_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VQNEG_V2_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP1]]
  return vqneg_s32(a);
}

// ALL-LABEL: @test_vqnegq_s32(
int32x4_t test_vqnegq_s32(int32x4_t a) {
  // CIR: cir.call @vqnegq_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VQNEGQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQNEGQ_V1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqneg.v4i32(<4 x i32> [[VQNEGQ_V_I]])
  // LLVM: [[VQNEGQ_V2_I:%.*]] = bitcast <4 x i32> [[VQNEGQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VQNEGQ_V2_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP1]]
  return vqnegq_s32(a);
}

// ALL-LABEL: @test_vqnegq_s64(
int64x2_t test_vqnegq_s64(int64x2_t a) {
  // CIR: cir.call @vqnegq_s64(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqneg" %{{.*}} : (!cir.vector<2 x !s64i>) -> !cir.vector<2 x !s64i>

  // LLVM-SAME: <2 x i64> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i64> [[A]] to <16 x i8>
  // LLVM: [[VQNEGQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <2 x i64>
  // LLVM: [[VQNEGQ_V1_I:%.*]] = call <2 x i64> @llvm.aarch64.neon.sqneg.v2i64(<2 x i64> [[VQNEGQ_V_I]])
  // LLVM: [[VQNEGQ_V2_I:%.*]] = bitcast <2 x i64> [[VQNEGQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VQNEGQ_V2_I]] to <2 x i64>
  // LLVM: ret <2 x i64> [[TMP1]]
  return vqnegq_s64(a);
}

//===------------------------------------------------------===//
// 2.1.8.1 Count leading sign bits
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#count-leading-sign-bits
//===------------------------------------------------------===//

// ALL-LABEL: @test_vcls_s8(
int8x8_t test_vcls_s8(int8x8_t a) {
  // CIR: cir.call @vcls_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCLS_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.cls.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VCLS_V_I]]
  return vcls_s8(a);
}

// ALL-LABEL: @test_vclsq_s8(
int8x16_t test_vclsq_s8(int8x16_t a) {
  // CIR: cir.call @vclsq_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCLSQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.cls.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VCLSQ_V_I]]
  return vclsq_s8(a);
}

// ALL-LABEL: @test_vcls_s16(
int16x4_t test_vcls_s16(int16x4_t a) {
  // CIR: cir.call @vcls_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[VCLS_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VCLS_V1_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.cls.v4i16(<4 x i16> [[VCLS_V_I]])
  // LLVM: [[VCLS_V2_I:%.*]] = bitcast <4 x i16> [[VCLS_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VCLS_V2_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP1]]
  return vcls_s16(a);
}

// ALL-LABEL: @test_vclsq_s16(
int16x8_t test_vclsq_s16(int16x8_t a) {
  // CIR: cir.call @vclsq_s16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VCLSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VCLSQ_V1_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.cls.v8i16(<8 x i16> [[VCLSQ_V_I]])
  // LLVM: [[VCLSQ_V2_I:%.*]] = bitcast <8 x i16> [[VCLSQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VCLSQ_V2_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP1]]
  return vclsq_s16(a);
}

// ALL-LABEL: @test_vcls_s32(
int32x2_t test_vcls_s32(int32x2_t a) {
  // CIR: cir.call @vcls_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[VCLS_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VCLS_V1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.cls.v2i32(<2 x i32> [[VCLS_V_I]])
  // LLVM: [[VCLS_V2_I:%.*]] = bitcast <2 x i32> [[VCLS_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VCLS_V2_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP1]]
  return vcls_s32(a);
}

// ALL-LABEL: @test_vclsq_s32(
int32x4_t test_vclsq_s32(int32x4_t a) {
  // CIR: cir.call @vclsq_s32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VCLSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VCLSQ_V1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.cls.v4i32(<4 x i32> [[VCLSQ_V_I]])
  // LLVM: [[VCLSQ_V2_I:%.*]] = bitcast <4 x i32> [[VCLSQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VCLSQ_V2_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP1]]
  return vclsq_s32(a);
}

// ALL-LABEL: @test_vcls_u8(
int8x8_t test_vcls_u8(uint8x8_t a) {
  // CIR: cir.call @vcls_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCLS_V_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.cls.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VCLS_V_I]]
  return vcls_u8(a);
}

// ALL-LABEL: @test_vclsq_u8(
int8x16_t test_vclsq_u8(uint8x16_t a) {
  // CIR: cir.call @vclsq_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCLSQ_V_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.cls.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VCLSQ_V_I]]
  return vclsq_u8(a);
}

// ALL-LABEL: @test_vcls_u16(
int16x4_t test_vcls_u16(uint16x4_t a) {
  // CIR: cir.call @vcls_u16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<4 x !s16i>) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[VCLS_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VCLS_V1_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.cls.v4i16(<4 x i16> [[VCLS_V_I]])
  // LLVM: [[VCLS_V2_I:%.*]] = bitcast <4 x i16> [[VCLS_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VCLS_V2_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP1]]
  return vcls_u16(a);
}

// ALL-LABEL: @test_vclsq_u16(
int16x8_t test_vclsq_u16(uint16x8_t a) {
  // CIR: cir.call @vclsq_u16(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<8 x !s16i>) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[VCLSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VCLSQ_V1_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.cls.v8i16(<8 x i16> [[VCLSQ_V_I]])
  // LLVM: [[VCLSQ_V2_I:%.*]] = bitcast <8 x i16> [[VCLSQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VCLSQ_V2_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP1]]
  return vclsq_u16(a);
}

// ALL-LABEL: @test_vcls_u32(
int32x2_t test_vcls_u32(uint32x2_t a) {
  // CIR: cir.call @vcls_u32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[VCLS_V_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VCLS_V1_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.cls.v2i32(<2 x i32> [[VCLS_V_I]])
  // LLVM: [[VCLS_V2_I:%.*]] = bitcast <2 x i32> [[VCLS_V1_I]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i8> [[VCLS_V2_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP1]]
  return vcls_u32(a);
}

// ALL-LABEL: @test_vclsq_u32(
int32x4_t test_vclsq_u32(uint32x4_t a) {
  // CIR: cir.call @vclsq_u32(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.cls" %{{.*}} : (!cir.vector<4 x !s32i>) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[VCLSQ_V_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VCLSQ_V1_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.cls.v4i32(<4 x i32> [[VCLSQ_V_I]])
  // LLVM: [[VCLSQ_V2_I:%.*]] = bitcast <4 x i32> [[VCLSQ_V1_I]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <16 x i8> [[VCLSQ_V2_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP1]]
  return vclsq_u32(a);
}

//===------------------------------------------------------===//
// 2.1.8.2 Count leading zeros
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#count-leading-zeros
//===------------------------------------------------------===//

// ALL-LABEL: @test_vclz_s8(
int8x8_t test_vclz_s8(int8x8_t a) {
  // CIR: cir.call @vclz_s8(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.bool) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZ_V_I:%.*]] = call <8 x i8> @llvm.ctlz.v8i8(<8 x i8> [[A]], i1 false)
  // LLVM: ret <8 x i8> [[VCLZ_V_I]]
  return vclz_s8(a);
}

// ALL-LABEL: @test_vclzq_s8(
int8x16_t test_vclzq_s8(int8x16_t a) {
  // CIR: cir.call @vclzq_s8(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.bool) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZQ_V_I:%.*]] = call <16 x i8> @llvm.ctlz.v16i8(<16 x i8> [[A]], i1 false)
  // LLVM: ret <16 x i8> [[VCLZQ_V_I]]
  return vclzq_s8(a);
}

// ALL-LABEL: @test_vclz_s16(
int16x4_t test_vclz_s16(int16x4_t a) {
  // CIR: cir.call @vclz_s16(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.bool) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZ_V1_I:%.*]] = call <4 x i16> @llvm.ctlz.v4i16(<4 x i16> {{%.*}}, i1 false)
  // LLVM: ret <4 x i16> {{%.*}}
  return vclz_s16(a);
}

// ALL-LABEL: @test_vclzq_s16(
int16x8_t test_vclzq_s16(int16x8_t a) {
  // CIR: cir.call @vclzq_s16(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.bool) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZQ_V1_I:%.*]] = call <8 x i16> @llvm.ctlz.v8i16(<8 x i16> {{%.*}}, i1 false)
  // LLVM: ret <8 x i16> {{%.*}}
  return vclzq_s16(a);
}

// ALL-LABEL: @test_vclz_s32(
int32x2_t test_vclz_s32(int32x2_t a) {
  // CIR: cir.call @vclz_s32(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.bool) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZ_V1_I:%.*]] = call <2 x i32> @llvm.ctlz.v2i32(<2 x i32> {{%.*}}, i1 false)
  // LLVM: ret <2 x i32> {{%.*}}
  return vclz_s32(a);
}

// ALL-LABEL: @test_vclzq_s32(
int32x4_t test_vclzq_s32(int32x4_t a) {
  // CIR: cir.call @vclzq_s32(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.bool) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZQ_V1_I:%.*]] = call <4 x i32> @llvm.ctlz.v4i32(<4 x i32> {{%.*}}, i1 false)
  // LLVM: ret <4 x i32> {{%.*}}
  return vclzq_s32(a);
}

// ALL-LABEL: @test_vclz_u8(
uint8x8_t test_vclz_u8(uint8x8_t a) {
  // CIR: cir.call @vclz_u8(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.bool) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZ_V_I:%.*]] = call <8 x i8> @llvm.ctlz.v8i8(<8 x i8> [[A]], i1 false)
  // LLVM: ret <8 x i8> [[VCLZ_V_I]]
  return vclz_u8(a);
}

// ALL-LABEL: @test_vclzq_u8(
uint8x16_t test_vclzq_u8(uint8x16_t a) {
  // CIR: cir.call @vclzq_u8(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.bool) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZQ_V_I:%.*]] = call <16 x i8> @llvm.ctlz.v16i8(<16 x i8> [[A]], i1 false)
  // LLVM: ret <16 x i8> [[VCLZQ_V_I]]
  return vclzq_u8(a);
}

// ALL-LABEL: @test_vclz_u16(
uint16x4_t test_vclz_u16(uint16x4_t a) {
  // CIR: cir.call @vclz_u16(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u16i>, !cir.bool) -> !cir.vector<4 x !u16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZ_V1_I:%.*]] = call <4 x i16> @llvm.ctlz.v4i16(<4 x i16> {{%.*}}, i1 false)
  // LLVM: ret <4 x i16> {{%.*}}
  return vclz_u16(a);
}

// ALL-LABEL: @test_vclzq_u16(
uint16x8_t test_vclzq_u16(uint16x8_t a) {
  // CIR: cir.call @vclzq_u16(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<8 x !u16i>, !cir.bool) -> !cir.vector<8 x !u16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZQ_V1_I:%.*]] = call <8 x i16> @llvm.ctlz.v8i16(<8 x i16> {{%.*}}, i1 false)
  // LLVM: ret <8 x i16> {{%.*}}
  return vclzq_u16(a);
}

// ALL-LABEL: @test_vclz_u32(
uint32x2_t test_vclz_u32(uint32x2_t a) {
  // CIR: cir.call @vclz_u32(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<2 x !u32i>, !cir.bool) -> !cir.vector<2 x !u32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZ_V1_I:%.*]] = call <2 x i32> @llvm.ctlz.v2i32(<2 x i32> {{%.*}}, i1 false)
  // LLVM: ret <2 x i32> {{%.*}}
  return vclz_u32(a);
}

// ALL-LABEL: @test_vclzq_u32(
uint32x4_t test_vclzq_u32(uint32x4_t a) {
  // CIR: cir.call @vclzq_u32(
  // CIR: cir.call_llvm_intrinsic "ctlz" %{{.*}}, %{{.*}} : (!cir.vector<4 x !u32i>, !cir.bool) -> !cir.vector<4 x !u32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]])
  // LLVM: [[VCLZQ_V1_I:%.*]] = call <4 x i32> @llvm.ctlz.v4i32(<4 x i32> {{%.*}}, i1 false)
  // LLVM: ret <4 x i32> {{%.*}}
  return vclzq_u32(a);
}

//===------------------------------------------------------===//
// 2.1.8.3 Population count
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#population-count
//===------------------------------------------------------===//

// ALL-LABEL: @test_vcnt_s8(
int8x8_t test_vcnt_s8(int8x8_t a) {
  // CIR: cir.call @vcnt_s8(
  // CIR: cir.call_llvm_intrinsic "ctpop" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCNT_V_I:%.*]] = call <8 x i8> @llvm.ctpop.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VCNT_V_I]]
  return vcnt_s8(a);
}

// ALL-LABEL: @test_vcntq_s8(
int8x16_t test_vcntq_s8(int8x16_t a) {
  // CIR: cir.call @vcntq_s8(
  // CIR: cir.call_llvm_intrinsic "ctpop" %{{.*}} : (!cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCNTQ_V_I:%.*]] = call <16 x i8> @llvm.ctpop.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VCNTQ_V_I]]
  return vcntq_s8(a);
}

// ALL-LABEL: @test_vcnt_u8(
uint8x8_t test_vcnt_u8(uint8x8_t a) {
  // CIR: cir.call @vcnt_u8(
  // CIR: cir.call_llvm_intrinsic "ctpop" %{{.*}} : (!cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCNT_V_I:%.*]] = call <8 x i8> @llvm.ctpop.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VCNT_V_I]]
  return vcnt_u8(a);
}

// ALL-LABEL: @test_vcntq_u8(
uint8x16_t test_vcntq_u8(uint8x16_t a) {
  // CIR: cir.call @vcntq_u8(
  // CIR: cir.call_llvm_intrinsic "ctpop" %{{.*}} : (!cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCNTQ_V_I:%.*]] = call <16 x i8> @llvm.ctpop.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VCNTQ_V_I]]
  return vcntq_u8(a);
}

// ALL-LABEL: @test_vcnt_p8(
poly8x8_t test_vcnt_p8(poly8x8_t a) {
  // CIR: cir.call @vcnt_p8(
  // CIR: cir.call_llvm_intrinsic "ctpop" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCNT_V_I:%.*]] = call <8 x i8> @llvm.ctpop.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VCNT_V_I]]
  return vcnt_p8(a);
}

// ALL-LABEL: @test_vcntq_p8(
poly8x16_t test_vcntq_p8(poly8x16_t a) {
  // CIR: cir.call @vcntq_p8(
  // CIR: cir.call_llvm_intrinsic "ctpop" %{{.*}} : (!cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VCNTQ_V_I:%.*]] = call <16 x i8> @llvm.ctpop.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VCNTQ_V_I]]
  return vcntq_p8(a);
}

//===------------------------------------------------------===//
// 2.1.9.2 Reverse bits within elements
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#reverse-bits-within-elements
//===------------------------------------------------------===//

// ALL-LABEL: @test_vrbit_s8(
int8x8_t test_vrbit_s8(int8x8_t a) {
  // CIR: cir.call @vrbit_s8(
  // CIR: cir.call_llvm_intrinsic "bitreverse" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VRBIT_I:%.*]] = call <8 x i8> @llvm.bitreverse.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VRBIT_I]]
  return vrbit_s8(a);
}

// ALL-LABEL: @test_vrbitq_s8(
int8x16_t test_vrbitq_s8(int8x16_t a) {
  // CIR: cir.call @vrbitq_s8(
  // CIR: cir.call_llvm_intrinsic "bitreverse" %{{.*}} : (!cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VRBIT_I:%.*]] = call <16 x i8> @llvm.bitreverse.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VRBIT_I]]
  return vrbitq_s8(a);
}

// ALL-LABEL: @test_vrbit_u8(
uint8x8_t test_vrbit_u8(uint8x8_t a) {
  // CIR: cir.call @vrbit_u8(
  // CIR: cir.call_llvm_intrinsic "bitreverse" %{{.*}} : (!cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VRBIT_I:%.*]] = call <8 x i8> @llvm.bitreverse.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VRBIT_I]]
  return vrbit_u8(a);
}

// ALL-LABEL: @test_vrbitq_u8(
uint8x16_t test_vrbitq_u8(uint8x16_t a) {
  // CIR: cir.call @vrbitq_u8(
  // CIR: cir.call_llvm_intrinsic "bitreverse" %{{.*}} : (!cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VRBIT_I:%.*]] = call <16 x i8> @llvm.bitreverse.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VRBIT_I]]
  return vrbitq_u8(a);
}

// ALL-LABEL: @test_vrbit_p8(
poly8x8_t test_vrbit_p8(poly8x8_t a) {
  // CIR: cir.call @vrbit_p8(
  // CIR: cir.call_llvm_intrinsic "bitreverse" %{{.*}} : (!cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VRBIT_I:%.*]] = call <8 x i8> @llvm.bitreverse.v8i8(<8 x i8> [[A]])
  // LLVM: ret <8 x i8> [[VRBIT_I]]
  return vrbit_p8(a);
}

// ALL-LABEL: @test_vrbitq_p8(
poly8x16_t test_vrbitq_p8(poly8x16_t a) {
  // CIR: cir.call @vrbitq_p8(
  // CIR: cir.call_llvm_intrinsic "bitreverse" %{{.*}} : (!cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]])
  // LLVM: [[VRBIT_I:%.*]] = call <16 x i8> @llvm.bitreverse.v16i8(<16 x i8> [[A]])
  // LLVM: ret <16 x i8> [[VRBIT_I]]
  return vrbitq_p8(a);
}
