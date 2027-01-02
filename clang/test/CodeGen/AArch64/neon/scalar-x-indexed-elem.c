// REQUIRES: aarch64-registered-target || arm-registered-target

// RUN:                   %clang_cc1_cg_arm64_neon           -emit-llvm %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa | FileCheck %s --check-prefixes=ALL,LLVM
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -fclangir -emit-llvm %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa | FileCheck %s --check-prefixes=ALL,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -fclangir -emit-cir  %s -disable-O0-optnone |                               FileCheck %s --check-prefixes=ALL,CIR %}

//=============================================================================
// NOTES
//
// This file contains tests that were originally located in
//  *  clang/test/CodeGen/AArch64/neon-scalar-x-indexed-elem.c.
// The main difference is the use of RUN lines that enable ClangIR lowering;
// therefore only builtins currently supported by ClangIR are tested here.
// Once ClangIR support is complete, this file is intended to replace the
// original test file.
//
// ACLE section headings based on v2025Q2 of the ACLE specification:
//  * https://arm-software.github.io/acle/neon_intrinsics/advsimd.html
//
// Different labels for CIR stem from an additional function call that is
// present at the AST and CIR levels, but is inlined at the LLVM IR level.
//
//=============================================================================

#include <arm_neon.h>

//===------------------------------------------------------===//
// 2.1.1.2.9 Saturating multiply by scalar and widen
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#saturating-multiply-by-scalar-and-widen
//===------------------------------------------------------===//

// ALL-LABEL: @test_vqdmulhh_lane_s16(
int16_t test_vqdmulhh_lane_s16(int16_t a, int16x4_t b) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !s32i] : !cir.vector<4 x !s16i>
  // CIR: cir.call @vqdmulhh_s16(

  // LLVM-SAME: i16 {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VGET_LANE:%.*]] = extractelement <4 x i16> [[B]], i{{32|64}} 3
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[VGET_LANE]], i64 0
  // LLVM: [[VQDMULHH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqdmulh.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQDMULHH_S16_I]], i64 0
  // LLVM: ret i16 [[TMP2]]
  return vqdmulhh_lane_s16(a, b, 3);
}

// ALL-LABEL: @test_vqdmulhs_lane_s32(
int32_t test_vqdmulhs_lane_s32(int32_t a, int32x2_t b) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !s32i] : !cir.vector<2 x !s32i>
  // CIR: cir.call @vqdmulhs_s32(

  // LLVM-SAME: i32 {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[VGET_LANE:%.*]] = extractelement <2 x i32> [[B]], i{{32|64}} 1
  // LLVM: [[VQDMULHS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqdmulh.i32(i32 [[A]], i32 [[VGET_LANE]])
  // LLVM: ret i32 [[VQDMULHS_S32_I]]
  return vqdmulhs_lane_s32(a, b, 1);
}

// ALL-LABEL: @test_vqdmulhh_laneq_s16(
int16_t test_vqdmulhh_laneq_s16(int16_t a, int16x8_t b) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !s32i] : !cir.vector<8 x !s16i>
  // CIR: cir.call @vqdmulhh_s16(

  // LLVM-SAME: i16 {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VGETQ_LANE:%.*]] = extractelement <8 x i16> [[B]], i{{32|64}} 7
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[VGETQ_LANE]], i64 0
  // LLVM: [[VQDMULHH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqdmulh.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQDMULHH_S16_I]], i64 0
  // LLVM: ret i16 [[TMP2]]
  return vqdmulhh_laneq_s16(a, b, 7);
}

// ALL-LABEL: @test_vqdmulhs_laneq_s32(
int32_t test_vqdmulhs_laneq_s32(int32_t a, int32x4_t b) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !s32i] : !cir.vector<4 x !s32i>
  // CIR: cir.call @vqdmulhs_s32(

  // LLVM-SAME: i32 {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[VGETQ_LANE:%.*]] = extractelement <4 x i32> [[B]], i{{32|64}} 3
  // LLVM: [[VQDMULHS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqdmulh.i32(i32 [[A]], i32 [[VGETQ_LANE]])
  // LLVM: ret i32 [[VQDMULHS_S32_I]]
  return vqdmulhs_laneq_s32(a, b, 3);
}

// ALL-LABEL: @test_vqrdmulhh_lane_s16(
int16_t test_vqrdmulhh_lane_s16(int16_t a, int16x4_t b) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !s32i] : !cir.vector<4 x !s16i>
  // CIR: cir.call @vqrdmulhh_s16(

  // LLVM-SAME: i16 {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VGET_LANE:%.*]] = extractelement <4 x i16> [[B]], i{{32|64}} 3
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[VGET_LANE]], i64 0
  // LLVM: [[VQRDMULHH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrdmulh.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQRDMULHH_S16_I]], i64 0
  // LLVM: ret i16 [[TMP2]]
  return vqrdmulhh_lane_s16(a, b, 3);
}

// ALL-LABEL: @test_vqrdmulhs_lane_s32(
int32_t test_vqrdmulhs_lane_s32(int32_t a, int32x2_t b) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !s32i] : !cir.vector<2 x !s32i>
  // CIR: cir.call @vqrdmulhs_s32(

  // LLVM-SAME: i32 {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[VGET_LANE:%.*]] = extractelement <2 x i32> [[B]], i{{32|64}} 1
  // LLVM: [[VQRDMULHS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqrdmulh.i32(i32 [[A]], i32 [[VGET_LANE]])
  // LLVM: ret i32 [[VQRDMULHS_S32_I]]
  return vqrdmulhs_lane_s32(a, b, 1);
}

// ALL-LABEL: @test_vqrdmulhh_laneq_s16(
int16_t test_vqrdmulhh_laneq_s16(int16_t a, int16x8_t b) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !s32i] : !cir.vector<8 x !s16i>
  // CIR: cir.call @vqrdmulhh_s16(

  // LLVM-SAME: i16 {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[B:%.*]])
  // LLVM: [[VGETQ_LANE:%.*]] = extractelement <8 x i16> [[B]], i{{32|64}} 7
  // LLVM: [[TMP0:%.*]] = insertelement <4 x i16> poison, i16 [[A]], i64 0
  // LLVM: [[TMP1:%.*]] = insertelement <4 x i16> poison, i16 [[VGETQ_LANE]], i64 0
  // LLVM: [[VQRDMULHH_S16_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrdmulh.v4i16(<4 x i16> [[TMP0]], <4 x i16> [[TMP1]])
  // LLVM: [[TMP2:%.*]] = extractelement <4 x i16> [[VQRDMULHH_S16_I]], i64 0
  // LLVM: ret i16 [[TMP2]]
  return vqrdmulhh_laneq_s16(a, b, 7);
}

// ALL-LABEL: @test_vqrdmulhs_laneq_s32(
int32_t test_vqrdmulhs_laneq_s32(int32_t a, int32x4_t b) {
  // CIR: cir.vec.extract %{{.*}}[%{{.*}} : !s32i] : !cir.vector<4 x !s32i>
  // CIR: cir.call @vqrdmulhs_s32(

  // LLVM-SAME: i32 {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[B:%.*]])
  // LLVM: [[VGETQ_LANE:%.*]] = extractelement <4 x i32> [[B]], i{{32|64}} 3
  // LLVM: [[VQRDMULHS_S32_I:%.*]] = call i32 @llvm.aarch64.neon.sqrdmulh.i32(i32 [[A]], i32 [[VGETQ_LANE]])
  // LLVM: ret i32 [[VQRDMULHS_S32_I]]
  return vqrdmulhs_laneq_s32(a, b, 3);
}
