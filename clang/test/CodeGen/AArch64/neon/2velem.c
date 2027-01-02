// REQUIRES: aarch64-registered-target || arm-registered-target

// RUN:                   %clang_cc1_cg_arm64_neon           -emit-llvm %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa | FileCheck %s --check-prefixes=ALL,LLVM
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -fclangir -emit-llvm %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa | FileCheck %s --check-prefixes=ALL,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -fclangir -emit-cir  %s -disable-O0-optnone |                               FileCheck %s --check-prefixes=ALL,CIR %}

//=============================================================================
// NOTES
//
// This file contains tests that were originally located in
//  *  clang/test/CodeGen/AArch64/neon-2velem.c.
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

// ALL-LABEL: @test_vqdmulh_lane_s16(
int16x4_t test_vqdmulh_lane_s16(int16x4_t a, int16x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V]] to <8 x i8>
  // LLVM: [[VQDMULH_LANE_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQDMULH_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQDMULH_LANE_V2:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqdmulh.lane.v4i16.v4i16(<4 x i16> [[VQDMULH_LANE_V]], <4 x i16> [[VQDMULH_LANE_V1]], i32 3)
  // LLVM: ret <4 x i16> [[VQDMULH_LANE_V2]]
  return vqdmulh_lane_s16(a, v, 3);
}

// ALL-LABEL: @test_vqdmulhq_lane_s16(
int16x8_t test_vqdmulhq_lane_s16(int16x8_t a, int16x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V]] to <8 x i8>
  // LLVM: [[VQDMULHQ_LANE_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQDMULHQ_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQDMULHQ_LANE_V2:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqdmulh.lane.v8i16.v4i16(<8 x i16> [[VQDMULHQ_LANE_V]], <4 x i16> [[VQDMULHQ_LANE_V1]], i32 3)
  // LLVM: ret <8 x i16> [[VQDMULHQ_LANE_V2]]
  return vqdmulhq_lane_s16(a, v, 3);
}

// ALL-LABEL: @test_vqdmulh_lane_s32(
int32x2_t test_vqdmulh_lane_s32(int32x2_t a, int32x2_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>, !s32i) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V]] to <8 x i8>
  // LLVM: [[VQDMULH_LANE_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQDMULH_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQDMULH_LANE_V2:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqdmulh.lane.v2i32.v2i32(<2 x i32> [[VQDMULH_LANE_V]], <2 x i32> [[VQDMULH_LANE_V1]], i32 1)
  // LLVM: ret <2 x i32> [[VQDMULH_LANE_V2]]
  return vqdmulh_lane_s32(a, v, 1);
}

// ALL-LABEL: @test_vqdmulhq_lane_s32(
int32x4_t test_vqdmulhq_lane_s32(int32x4_t a, int32x2_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<2 x !s32i>, !s32i) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V]] to <8 x i8>
  // LLVM: [[VQDMULHQ_LANE_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQDMULHQ_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQDMULHQ_LANE_V2:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqdmulh.lane.v4i32.v2i32(<4 x i32> [[VQDMULHQ_LANE_V]], <2 x i32> [[VQDMULHQ_LANE_V1]], i32 1)
  // LLVM: ret <4 x i32> [[VQDMULHQ_LANE_V2]]
  return vqdmulhq_lane_s32(a, v, 1);
}

// ALL-LABEL: @test_vqrdmulh_lane_s16(
int16x4_t test_vqrdmulh_lane_s16(int16x4_t a, int16x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V]] to <8 x i8>
  // LLVM: [[VQRDMULH_LANE_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQRDMULH_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQRDMULH_LANE_V2:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrdmulh.lane.v4i16.v4i16(<4 x i16> [[VQRDMULH_LANE_V]], <4 x i16> [[VQRDMULH_LANE_V1]], i32 3)
  // LLVM: ret <4 x i16> [[VQRDMULH_LANE_V2]]
  return vqrdmulh_lane_s16(a, v, 3);
}

// ALL-LABEL: @test_vqrdmulhq_lane_s16(
int16x8_t test_vqrdmulhq_lane_s16(int16x8_t a, int16x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V]] to <8 x i8>
  // LLVM: [[VQRDMULHQ_LANE_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQRDMULHQ_LANE_V2:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqrdmulh.lane.v8i16.v4i16(<8 x i16> [[VQRDMULHQ_LANE_V]], <4 x i16> [[VQRDMULHQ_LANE_V1]], i32 3)
  // LLVM: ret <8 x i16> [[VQRDMULHQ_LANE_V2]]
  return vqrdmulhq_lane_s16(a, v, 3);
}

// ALL-LABEL: @test_vqrdmulh_lane_s32(
int32x2_t test_vqrdmulh_lane_s32(int32x2_t a, int32x2_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>, !s32i) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V]] to <8 x i8>
  // LLVM: [[VQRDMULH_LANE_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQRDMULH_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQRDMULH_LANE_V2:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrdmulh.lane.v2i32.v2i32(<2 x i32> [[VQRDMULH_LANE_V]], <2 x i32> [[VQRDMULH_LANE_V1]], i32 1)
  // LLVM: ret <2 x i32> [[VQRDMULH_LANE_V2]]
  return vqrdmulh_lane_s32(a, v, 1);
}

// ALL-LABEL: @test_vqrdmulhq_lane_s32(
int32x4_t test_vqrdmulhq_lane_s32(int32x4_t a, int32x2_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<2 x !s32i>, !s32i) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V]] to <8 x i8>
  // LLVM: [[VQRDMULHQ_LANE_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQRDMULHQ_LANE_V2:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqrdmulh.lane.v4i32.v2i32(<4 x i32> [[VQRDMULHQ_LANE_V]], <2 x i32> [[VQRDMULHQ_LANE_V1]], i32 1)
  // LLVM: ret <4 x i32> [[VQRDMULHQ_LANE_V2]]
  return vqrdmulhq_lane_s32(a, v, 1);
}

// ALL-LABEL: @test_vqdmulh_lane_s16_0(
int16x4_t test_vqdmulh_lane_s16_0(int16x4_t a, int16x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V]] to <8 x i8>
  // LLVM: [[VQDMULH_LANE_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQDMULH_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQDMULH_LANE_V2:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqdmulh.lane.v4i16.v4i16(<4 x i16> [[VQDMULH_LANE_V]], <4 x i16> [[VQDMULH_LANE_V1]], i32 0)
  // LLVM: ret <4 x i16> [[VQDMULH_LANE_V2]]
  return vqdmulh_lane_s16(a, v, 0);
}

// ALL-LABEL: @test_vqdmulhq_lane_s16_0(
int16x8_t test_vqdmulhq_lane_s16_0(int16x8_t a, int16x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V]] to <8 x i8>
  // LLVM: [[VQDMULHQ_LANE_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQDMULHQ_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQDMULHQ_LANE_V2:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqdmulh.lane.v8i16.v4i16(<8 x i16> [[VQDMULHQ_LANE_V]], <4 x i16> [[VQDMULHQ_LANE_V1]], i32 0)
  // LLVM: ret <8 x i16> [[VQDMULHQ_LANE_V2]]
  return vqdmulhq_lane_s16(a, v, 0);
}

// ALL-LABEL: @test_vqdmulh_lane_s32_0(
int32x2_t test_vqdmulh_lane_s32_0(int32x2_t a, int32x2_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>, !s32i) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V]] to <8 x i8>
  // LLVM: [[VQDMULH_LANE_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQDMULH_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQDMULH_LANE_V2:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqdmulh.lane.v2i32.v2i32(<2 x i32> [[VQDMULH_LANE_V]], <2 x i32> [[VQDMULH_LANE_V1]], i32 0)
  // LLVM: ret <2 x i32> [[VQDMULH_LANE_V2]]
  return vqdmulh_lane_s32(a, v, 0);
}

// ALL-LABEL: @test_vqdmulhq_lane_s32_0(
int32x4_t test_vqdmulhq_lane_s32_0(int32x4_t a, int32x2_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<2 x !s32i>, !s32i) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V]] to <8 x i8>
  // LLVM: [[VQDMULHQ_LANE_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQDMULHQ_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQDMULHQ_LANE_V2:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqdmulh.lane.v4i32.v2i32(<4 x i32> [[VQDMULHQ_LANE_V]], <2 x i32> [[VQDMULHQ_LANE_V1]], i32 0)
  // LLVM: ret <4 x i32> [[VQDMULHQ_LANE_V2]]
  return vqdmulhq_lane_s32(a, v, 0);
}

// ALL-LABEL: @test_vqrdmulh_lane_s16_0(
int16x4_t test_vqrdmulh_lane_s16_0(int16x4_t a, int16x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V]] to <8 x i8>
  // LLVM: [[VQRDMULH_LANE_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQRDMULH_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQRDMULH_LANE_V2:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrdmulh.lane.v4i16.v4i16(<4 x i16> [[VQRDMULH_LANE_V]], <4 x i16> [[VQRDMULH_LANE_V1]], i32 0)
  // LLVM: ret <4 x i16> [[VQRDMULH_LANE_V2]]
  return vqrdmulh_lane_s16(a, v, 0);
}

// ALL-LABEL: @test_vqrdmulhq_lane_s16_0(
int16x8_t test_vqrdmulhq_lane_s16_0(int16x8_t a, int16x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<4 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <4 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[V]] to <8 x i8>
  // LLVM: [[VQRDMULHQ_LANE_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQRDMULHQ_LANE_V2:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqrdmulh.lane.v8i16.v4i16(<8 x i16> [[VQRDMULHQ_LANE_V]], <4 x i16> [[VQRDMULHQ_LANE_V1]], i32 0)
  // LLVM: ret <8 x i16> [[VQRDMULHQ_LANE_V2]]
  return vqrdmulhq_lane_s16(a, v, 0);
}

// ALL-LABEL: @test_vqrdmulh_lane_s32_0(
int32x2_t test_vqrdmulh_lane_s32_0(int32x2_t a, int32x2_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<2 x !s32i>, !s32i) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V]] to <8 x i8>
  // LLVM: [[VQRDMULH_LANE_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQRDMULH_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQRDMULH_LANE_V2:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrdmulh.lane.v2i32.v2i32(<2 x i32> [[VQRDMULH_LANE_V]], <2 x i32> [[VQRDMULH_LANE_V1]], i32 0)
  // LLVM: ret <2 x i32> [[VQRDMULH_LANE_V2]]
  return vqrdmulh_lane_s32(a, v, 0);
}

// ALL-LABEL: @test_vqrdmulhq_lane_s32_0(
int32x4_t test_vqrdmulhq_lane_s32_0(int32x4_t a, int32x2_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.lane" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<2 x !s32i>, !s32i) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <2 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[V]] to <8 x i8>
  // LLVM: [[VQRDMULHQ_LANE_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_LANE_V1:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQRDMULHQ_LANE_V2:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqrdmulh.lane.v4i32.v2i32(<4 x i32> [[VQRDMULHQ_LANE_V]], <2 x i32> [[VQRDMULHQ_LANE_V1]], i32 0)
  // LLVM: ret <4 x i32> [[VQRDMULHQ_LANE_V2]]
  return vqrdmulhq_lane_s32(a, v, 0);
}

// ALL-LABEL: @test_vqdmulh_n_s16(
int16x4_t test_vqdmulh_n_s16(int16x4_t a, int16_t b) {
  // CIR: cir.call @vqdmulh_n_s16(
  // CIR: cir.vec.create(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !s16i, !s16i, !s16i, !s16i) : !cir.vector<4 x !s16i>
  // CIR: cir.call @vqdmulh_s16(

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], i16 {{.*}} [[B:%.*]])
  // LLVM: [[VECINIT_I:%.*]] = insertelement <4 x i16> poison, i16 [[B]], i{{32|64}} 0
  // LLVM: [[VECINIT1_I:%.*]] = insertelement <4 x i16> [[VECINIT_I]], i16 [[B]], i{{32|64}} 1
  // LLVM: [[VECINIT2_I:%.*]] = insertelement <4 x i16> [[VECINIT1_I]], i16 [[B]], i{{32|64}} 2
  // LLVM: [[VECINIT3_I:%.*]] = insertelement <4 x i16> [[VECINIT2_I]], i16 [[B]], i{{32|64}} 3
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[VECINIT3_I]] to <8 x i8>
  // LLVM: [[VQDMULH_V_I_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQDMULH_V1_I_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQDMULH_V2_I_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqdmulh.v4i16(<4 x i16> [[VQDMULH_V_I_I]], <4 x i16> [[VQDMULH_V1_I_I]])
  // LLVM: [[VQDMULH_V3_I_I:%.*]] = bitcast <4 x i16> [[VQDMULH_V2_I_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQDMULH_V3_I_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vqdmulh_n_s16(a, b);
}

// ALL-LABEL: @test_vqdmulhq_n_s16(
int16x8_t test_vqdmulhq_n_s16(int16x8_t a, int16_t b) {
  // CIR: cir.call @vqdmulhq_n_s16(
  // CIR: cir.vec.create(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !s16i, !s16i, !s16i, !s16i, !s16i, !s16i, !s16i, !s16i) : !cir.vector<8 x !s16i>
  // CIR: cir.call @vqdmulhq_s16(

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], i16 {{.*}} [[B:%.*]])
  // LLVM: [[VECINIT_I:%.*]] = insertelement <8 x i16> poison, i16 [[B]], i{{32|64}} 0
  // LLVM: [[VECINIT1_I:%.*]] = insertelement <8 x i16> [[VECINIT_I]], i16 [[B]], i{{32|64}} 1
  // LLVM: [[VECINIT2_I:%.*]] = insertelement <8 x i16> [[VECINIT1_I]], i16 [[B]], i{{32|64}} 2
  // LLVM: [[VECINIT3_I:%.*]] = insertelement <8 x i16> [[VECINIT2_I]], i16 [[B]], i{{32|64}} 3
  // LLVM: [[VECINIT4_I:%.*]] = insertelement <8 x i16> [[VECINIT3_I]], i16 [[B]], i{{32|64}} 4
  // LLVM: [[VECINIT5_I:%.*]] = insertelement <8 x i16> [[VECINIT4_I]], i16 [[B]], i{{32|64}} 5
  // LLVM: [[VECINIT6_I:%.*]] = insertelement <8 x i16> [[VECINIT5_I]], i16 [[B]], i{{32|64}} 6
  // LLVM: [[VECINIT7_I:%.*]] = insertelement <8 x i16> [[VECINIT6_I]], i16 [[B]], i{{32|64}} 7
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[VECINIT7_I]] to <16 x i8>
  // LLVM: [[VQDMULHQ_V_I_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQDMULHQ_V1_I_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQDMULHQ_V2_I_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqdmulh.v8i16(<8 x i16> [[VQDMULHQ_V_I_I]], <8 x i16> [[VQDMULHQ_V1_I_I]])
  // LLVM: [[VQDMULHQ_V3_I_I:%.*]] = bitcast <8 x i16> [[VQDMULHQ_V2_I_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQDMULHQ_V3_I_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vqdmulhq_n_s16(a, b);
}

// ALL-LABEL: @test_vqdmulh_n_s32(
int32x2_t test_vqdmulh_n_s32(int32x2_t a, int32_t b) {
  // CIR: cir.call @vqdmulh_n_s32(
  // CIR: cir.vec.create(%{{.*}}, %{{.*}} : !s32i, !s32i) : !cir.vector<2 x !s32i>
  // CIR: cir.call @vqdmulh_s32(

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], i32 {{.*}} [[B:%.*]])
  // LLVM: [[VECINIT_I:%.*]] = insertelement <2 x i32> poison, i32 [[B]], i{{32|64}} 0
  // LLVM: [[VECINIT1_I:%.*]] = insertelement <2 x i32> [[VECINIT_I]], i32 [[B]], i{{32|64}} 1
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[VECINIT1_I]] to <8 x i8>
  // LLVM: [[VQDMULH_V_I_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQDMULH_V1_I_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQDMULH_V2_I_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqdmulh.v2i32(<2 x i32> [[VQDMULH_V_I_I]], <2 x i32> [[VQDMULH_V1_I_I]])
  // LLVM: [[VQDMULH_V3_I_I:%.*]] = bitcast <2 x i32> [[VQDMULH_V2_I_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQDMULH_V3_I_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vqdmulh_n_s32(a, b);
}

// ALL-LABEL: @test_vqdmulhq_n_s32(
int32x4_t test_vqdmulhq_n_s32(int32x4_t a, int32_t b) {
  // CIR: cir.call @vqdmulhq_n_s32(
  // CIR: cir.vec.create(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !s32i, !s32i, !s32i, !s32i) : !cir.vector<4 x !s32i>
  // CIR: cir.call @vqdmulhq_s32(

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], i32 {{.*}} [[B:%.*]])
  // LLVM: [[VECINIT_I:%.*]] = insertelement <4 x i32> poison, i32 [[B]], i{{32|64}} 0
  // LLVM: [[VECINIT1_I:%.*]] = insertelement <4 x i32> [[VECINIT_I]], i32 [[B]], i{{32|64}} 1
  // LLVM: [[VECINIT2_I:%.*]] = insertelement <4 x i32> [[VECINIT1_I]], i32 [[B]], i{{32|64}} 2
  // LLVM: [[VECINIT3_I:%.*]] = insertelement <4 x i32> [[VECINIT2_I]], i32 [[B]], i{{32|64}} 3
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[VECINIT3_I]] to <16 x i8>
  // LLVM: [[VQDMULHQ_V_I_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQDMULHQ_V1_I_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQDMULHQ_V2_I_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqdmulh.v4i32(<4 x i32> [[VQDMULHQ_V_I_I]], <4 x i32> [[VQDMULHQ_V1_I_I]])
  // LLVM: [[VQDMULHQ_V3_I_I:%.*]] = bitcast <4 x i32> [[VQDMULHQ_V2_I_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQDMULHQ_V3_I_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vqdmulhq_n_s32(a, b);
}

// ALL-LABEL: @test_vqrdmulh_n_s16(
int16x4_t test_vqrdmulh_n_s16(int16x4_t a, int16_t b) {
  // CIR: cir.call @vqrdmulh_n_s16(
  // CIR: cir.vec.create(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !s16i, !s16i, !s16i, !s16i) : !cir.vector<4 x !s16i>
  // CIR: cir.call @vqrdmulh_s16(

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], i16 {{.*}} [[B:%.*]])
  // LLVM: [[VECINIT_I:%.*]] = insertelement <4 x i16> poison, i16 [[B]], i{{32|64}} 0
  // LLVM: [[VECINIT1_I:%.*]] = insertelement <4 x i16> [[VECINIT_I]], i16 [[B]], i{{32|64}} 1
  // LLVM: [[VECINIT2_I:%.*]] = insertelement <4 x i16> [[VECINIT1_I]], i16 [[B]], i{{32|64}} 2
  // LLVM: [[VECINIT3_I:%.*]] = insertelement <4 x i16> [[VECINIT2_I]], i16 [[B]], i{{32|64}} 3
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i16> [[VECINIT3_I]] to <8 x i8>
  // LLVM: [[VQRDMULH_V_I_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQRDMULH_V1_I_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <4 x i16>
  // LLVM: [[VQRDMULH_V2_I_I:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrdmulh.v4i16(<4 x i16> [[VQRDMULH_V_I_I]], <4 x i16> [[VQRDMULH_V1_I_I]])
  // LLVM: [[VQRDMULH_V3_I_I:%.*]] = bitcast <4 x i16> [[VQRDMULH_V2_I_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRDMULH_V3_I_I]] to <4 x i16>
  // LLVM: ret <4 x i16> [[TMP2]]
  return vqrdmulh_n_s16(a, b);
}

// ALL-LABEL: @test_vqrdmulhq_n_s16(
int16x8_t test_vqrdmulhq_n_s16(int16x8_t a, int16_t b) {
  // CIR: cir.call @vqrdmulhq_n_s16(
  // CIR: cir.vec.create(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !s16i, !s16i, !s16i, !s16i, !s16i, !s16i, !s16i, !s16i) : !cir.vector<8 x !s16i>
  // CIR: cir.call @vqrdmulhq_s16(

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], i16 {{.*}} [[B:%.*]])
  // LLVM: [[VECINIT_I:%.*]] = insertelement <8 x i16> poison, i16 [[B]], i{{32|64}} 0
  // LLVM: [[VECINIT1_I:%.*]] = insertelement <8 x i16> [[VECINIT_I]], i16 [[B]], i{{32|64}} 1
  // LLVM: [[VECINIT2_I:%.*]] = insertelement <8 x i16> [[VECINIT1_I]], i16 [[B]], i{{32|64}} 2
  // LLVM: [[VECINIT3_I:%.*]] = insertelement <8 x i16> [[VECINIT2_I]], i16 [[B]], i{{32|64}} 3
  // LLVM: [[VECINIT4_I:%.*]] = insertelement <8 x i16> [[VECINIT3_I]], i16 [[B]], i{{32|64}} 4
  // LLVM: [[VECINIT5_I:%.*]] = insertelement <8 x i16> [[VECINIT4_I]], i16 [[B]], i{{32|64}} 5
  // LLVM: [[VECINIT6_I:%.*]] = insertelement <8 x i16> [[VECINIT5_I]], i16 [[B]], i{{32|64}} 6
  // LLVM: [[VECINIT7_I:%.*]] = insertelement <8 x i16> [[VECINIT6_I]], i16 [[B]], i{{32|64}} 7
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[VECINIT7_I]] to <16 x i8>
  // LLVM: [[VQRDMULHQ_V_I_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_V1_I_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_V2_I_I:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqrdmulh.v8i16(<8 x i16> [[VQRDMULHQ_V_I_I]], <8 x i16> [[VQRDMULHQ_V1_I_I]])
  // LLVM: [[VQRDMULHQ_V3_I_I:%.*]] = bitcast <8 x i16> [[VQRDMULHQ_V2_I_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRDMULHQ_V3_I_I]] to <8 x i16>
  // LLVM: ret <8 x i16> [[TMP2]]
  return vqrdmulhq_n_s16(a, b);
}

// ALL-LABEL: @test_vqrdmulh_n_s32(
int32x2_t test_vqrdmulh_n_s32(int32x2_t a, int32_t b) {
  // CIR: cir.call @vqrdmulh_n_s32(
  // CIR: cir.vec.create(%{{.*}}, %{{.*}} : !s32i, !s32i) : !cir.vector<2 x !s32i>
  // CIR: cir.call @vqrdmulh_s32(

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], i32 {{.*}} [[B:%.*]])
  // LLVM: [[VECINIT_I:%.*]] = insertelement <2 x i32> poison, i32 [[B]], i{{32|64}} 0
  // LLVM: [[VECINIT1_I:%.*]] = insertelement <2 x i32> [[VECINIT_I]], i32 [[B]], i{{32|64}} 1
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <2 x i32> [[VECINIT1_I]] to <8 x i8>
  // LLVM: [[VQRDMULH_V_I_I:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQRDMULH_V1_I_I:%.*]] = bitcast <8 x i8> [[TMP1]] to <2 x i32>
  // LLVM: [[VQRDMULH_V2_I_I:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrdmulh.v2i32(<2 x i32> [[VQRDMULH_V_I_I]], <2 x i32> [[VQRDMULH_V1_I_I]])
  // LLVM: [[VQRDMULH_V3_I_I:%.*]] = bitcast <2 x i32> [[VQRDMULH_V2_I_I]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <8 x i8> [[VQRDMULH_V3_I_I]] to <2 x i32>
  // LLVM: ret <2 x i32> [[TMP2]]
  return vqrdmulh_n_s32(a, b);
}

// ALL-LABEL: @test_vqrdmulhq_n_s32(
int32x4_t test_vqrdmulhq_n_s32(int32x4_t a, int32_t b) {
  // CIR: cir.call @vqrdmulhq_n_s32(
  // CIR: cir.vec.create(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !s32i, !s32i, !s32i, !s32i) : !cir.vector<4 x !s32i>
  // CIR: cir.call @vqrdmulhq_s32(

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], i32 {{.*}} [[B:%.*]])
  // LLVM: [[VECINIT_I:%.*]] = insertelement <4 x i32> poison, i32 [[B]], i{{32|64}} 0
  // LLVM: [[VECINIT1_I:%.*]] = insertelement <4 x i32> [[VECINIT_I]], i32 [[B]], i{{32|64}} 1
  // LLVM: [[VECINIT2_I:%.*]] = insertelement <4 x i32> [[VECINIT1_I]], i32 [[B]], i{{32|64}} 2
  // LLVM: [[VECINIT3_I:%.*]] = insertelement <4 x i32> [[VECINIT2_I]], i32 [[B]], i{{32|64}} 3
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[VECINIT3_I]] to <16 x i8>
  // LLVM: [[VQRDMULHQ_V_I_I:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_V1_I_I:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_V2_I_I:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqrdmulh.v4i32(<4 x i32> [[VQRDMULHQ_V_I_I]], <4 x i32> [[VQRDMULHQ_V1_I_I]])
  // LLVM: [[VQRDMULHQ_V3_I_I:%.*]] = bitcast <4 x i32> [[VQRDMULHQ_V2_I_I]] to <16 x i8>
  // LLVM: [[TMP2:%.*]] = bitcast <16 x i8> [[VQRDMULHQ_V3_I_I]] to <4 x i32>
  // LLVM: ret <4 x i32> [[TMP2]]
  return vqrdmulhq_n_s32(a, b);
}

// ALL-LABEL: @test_vqdmulh_laneq_s16_0(
int16x4_t test_vqdmulh_laneq_s16_0(int16x4_t a, int16x8_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V]] to <16 x i8>
  // LLVM: [[VQDMULH_LANEQ_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQDMULH_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQDMULH_LANEQ_V2:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqdmulh.laneq.v4i16.v8i16(<4 x i16> [[VQDMULH_LANEQ_V]], <8 x i16> [[VQDMULH_LANEQ_V1]], i32 0)
  // LLVM: ret <4 x i16> [[VQDMULH_LANEQ_V2]]
  return vqdmulh_laneq_s16(a, v, 0);
}

// ALL-LABEL: @test_vqdmulhq_laneq_s16_0(
int16x8_t test_vqdmulhq_laneq_s16_0(int16x8_t a, int16x8_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V]] to <16 x i8>
  // LLVM: [[VQDMULHQ_LANEQ_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQDMULHQ_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQDMULHQ_LANEQ_V2:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqdmulh.laneq.v8i16.v8i16(<8 x i16> [[VQDMULHQ_LANEQ_V]], <8 x i16> [[VQDMULHQ_LANEQ_V1]], i32 0)
  // LLVM: ret <8 x i16> [[VQDMULHQ_LANEQ_V2]]
  return vqdmulhq_laneq_s16(a, v, 0);
}

// ALL-LABEL: @test_vqdmulh_laneq_s32_0(
int32x2_t test_vqdmulh_laneq_s32_0(int32x2_t a, int32x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<4 x !s32i>, !s32i) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V]] to <16 x i8>
  // LLVM: [[VQDMULH_LANEQ_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQDMULH_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQDMULH_LANEQ_V2:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqdmulh.laneq.v2i32.v4i32(<2 x i32> [[VQDMULH_LANEQ_V]], <4 x i32> [[VQDMULH_LANEQ_V1]], i32 0)
  // LLVM: ret <2 x i32> [[VQDMULH_LANEQ_V2]]
  return vqdmulh_laneq_s32(a, v, 0);
}

// ALL-LABEL: @test_vqdmulhq_laneq_s32_0(
int32x4_t test_vqdmulhq_laneq_s32_0(int32x4_t a, int32x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>, !s32i) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V]] to <16 x i8>
  // LLVM: [[VQDMULHQ_LANEQ_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQDMULHQ_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQDMULHQ_LANEQ_V2:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqdmulh.laneq.v4i32.v4i32(<4 x i32> [[VQDMULHQ_LANEQ_V]], <4 x i32> [[VQDMULHQ_LANEQ_V1]], i32 0)
  // LLVM: ret <4 x i32> [[VQDMULHQ_LANEQ_V2]]
  return vqdmulhq_laneq_s32(a, v, 0);
}

// ALL-LABEL: @test_vqrdmulh_laneq_s16_0(
int16x4_t test_vqrdmulh_laneq_s16_0(int16x4_t a, int16x8_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V]] to <16 x i8>
  // LLVM: [[VQRDMULH_LANEQ_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQRDMULH_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQRDMULH_LANEQ_V2:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrdmulh.laneq.v4i16.v8i16(<4 x i16> [[VQRDMULH_LANEQ_V]], <8 x i16> [[VQRDMULH_LANEQ_V1]], i32 0)
  // LLVM: ret <4 x i16> [[VQRDMULH_LANEQ_V2]]
  return vqrdmulh_laneq_s16(a, v, 0);
}

// ALL-LABEL: @test_vqrdmulhq_laneq_s16_0(
int16x8_t test_vqrdmulhq_laneq_s16_0(int16x8_t a, int16x8_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V]] to <16 x i8>
  // LLVM: [[VQRDMULHQ_LANEQ_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_LANEQ_V2:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqrdmulh.laneq.v8i16.v8i16(<8 x i16> [[VQRDMULHQ_LANEQ_V]], <8 x i16> [[VQRDMULHQ_LANEQ_V1]], i32 0)
  // LLVM: ret <8 x i16> [[VQRDMULHQ_LANEQ_V2]]
  return vqrdmulhq_laneq_s16(a, v, 0);
}

// ALL-LABEL: @test_vqrdmulh_laneq_s32_0(
int32x2_t test_vqrdmulh_laneq_s32_0(int32x2_t a, int32x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<4 x !s32i>, !s32i) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V]] to <16 x i8>
  // LLVM: [[VQRDMULH_LANEQ_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQRDMULH_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQRDMULH_LANEQ_V2:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrdmulh.laneq.v2i32.v4i32(<2 x i32> [[VQRDMULH_LANEQ_V]], <4 x i32> [[VQRDMULH_LANEQ_V1]], i32 0)
  // LLVM: ret <2 x i32> [[VQRDMULH_LANEQ_V2]]
  return vqrdmulh_laneq_s32(a, v, 0);
}

// ALL-LABEL: @test_vqrdmulhq_laneq_s32_0(
int32x4_t test_vqrdmulhq_laneq_s32_0(int32x4_t a, int32x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>, !s32i) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V]] to <16 x i8>
  // LLVM: [[VQRDMULHQ_LANEQ_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_LANEQ_V2:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqrdmulh.laneq.v4i32.v4i32(<4 x i32> [[VQRDMULHQ_LANEQ_V]], <4 x i32> [[VQRDMULHQ_LANEQ_V1]], i32 0)
  // LLVM: ret <4 x i32> [[VQRDMULHQ_LANEQ_V2]]
  return vqrdmulhq_laneq_s32(a, v, 0);
}

// ALL-LABEL: @test_vqdmulh_laneq_s16(
int16x4_t test_vqdmulh_laneq_s16(int16x4_t a, int16x8_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V]] to <16 x i8>
  // LLVM: [[VQDMULH_LANEQ_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQDMULH_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQDMULH_LANEQ_V2:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqdmulh.laneq.v4i16.v8i16(<4 x i16> [[VQDMULH_LANEQ_V]], <8 x i16> [[VQDMULH_LANEQ_V1]], i32 7)
  // LLVM: ret <4 x i16> [[VQDMULH_LANEQ_V2]]
  return vqdmulh_laneq_s16(a, v, 7);
}

// ALL-LABEL: @test_vqdmulhq_laneq_s16(
int16x8_t test_vqdmulhq_laneq_s16(int16x8_t a, int16x8_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V]] to <16 x i8>
  // LLVM: [[VQDMULHQ_LANEQ_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQDMULHQ_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQDMULHQ_LANEQ_V2:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqdmulh.laneq.v8i16.v8i16(<8 x i16> [[VQDMULHQ_LANEQ_V]], <8 x i16> [[VQDMULHQ_LANEQ_V1]], i32 7)
  // LLVM: ret <8 x i16> [[VQDMULHQ_LANEQ_V2]]
  return vqdmulhq_laneq_s16(a, v, 7);
}

// ALL-LABEL: @test_vqdmulh_laneq_s32(
int32x2_t test_vqdmulh_laneq_s32(int32x2_t a, int32x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<4 x !s32i>, !s32i) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V]] to <16 x i8>
  // LLVM: [[VQDMULH_LANEQ_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQDMULH_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQDMULH_LANEQ_V2:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqdmulh.laneq.v2i32.v4i32(<2 x i32> [[VQDMULH_LANEQ_V]], <4 x i32> [[VQDMULH_LANEQ_V1]], i32 3)
  // LLVM: ret <2 x i32> [[VQDMULH_LANEQ_V2]]
  return vqdmulh_laneq_s32(a, v, 3);
}

// ALL-LABEL: @test_vqdmulhq_laneq_s32(
int32x4_t test_vqdmulhq_laneq_s32(int32x4_t a, int32x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>, !s32i) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V]] to <16 x i8>
  // LLVM: [[VQDMULHQ_LANEQ_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQDMULHQ_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQDMULHQ_LANEQ_V2:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqdmulh.laneq.v4i32.v4i32(<4 x i32> [[VQDMULHQ_LANEQ_V]], <4 x i32> [[VQDMULHQ_LANEQ_V1]], i32 3)
  // LLVM: ret <4 x i32> [[VQDMULHQ_LANEQ_V2]]
  return vqdmulhq_laneq_s32(a, v, 3);
}

// ALL-LABEL: @test_vqrdmulh_laneq_s16(
int16x4_t test_vqrdmulh_laneq_s16(int16x4_t a, int16x8_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<4 x !s16i>

  // LLVM-SAME: <4 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i16> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V]] to <16 x i8>
  // LLVM: [[VQRDMULH_LANEQ_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <4 x i16>
  // LLVM: [[VQRDMULH_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQRDMULH_LANEQ_V2:%.*]] = call <4 x i16> @llvm.aarch64.neon.sqrdmulh.laneq.v4i16.v8i16(<4 x i16> [[VQRDMULH_LANEQ_V]], <8 x i16> [[VQRDMULH_LANEQ_V1]], i32 7)
  // LLVM: ret <4 x i16> [[VQRDMULH_LANEQ_V2]]
  return vqrdmulh_laneq_s16(a, v, 7);
}

// ALL-LABEL: @test_vqrdmulhq_laneq_s16(
int16x8_t test_vqrdmulhq_laneq_s16(int16x8_t a, int16x8_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s16i>, !cir.vector<8 x !s16i>, !s32i) -> !cir.vector<8 x !s16i>

  // LLVM-SAME: <8 x i16> {{.*}} [[A:%.*]], <8 x i16> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <8 x i16> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <8 x i16> [[V]] to <16 x i8>
  // LLVM: [[VQRDMULHQ_LANEQ_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <8 x i16>
  // LLVM: [[VQRDMULHQ_LANEQ_V2:%.*]] = call <8 x i16> @llvm.aarch64.neon.sqrdmulh.laneq.v8i16.v8i16(<8 x i16> [[VQRDMULHQ_LANEQ_V]], <8 x i16> [[VQRDMULHQ_LANEQ_V1]], i32 7)
  // LLVM: ret <8 x i16> [[VQRDMULHQ_LANEQ_V2]]
  return vqrdmulhq_laneq_s16(a, v, 7);
}

// ALL-LABEL: @test_vqrdmulh_laneq_s32(
int32x2_t test_vqrdmulh_laneq_s32(int32x2_t a, int32x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<2 x !s32i>, !cir.vector<4 x !s32i>, !s32i) -> !cir.vector<2 x !s32i>

  // LLVM-SAME: <2 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <2 x i32> [[A]] to <8 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V]] to <16 x i8>
  // LLVM: [[VQRDMULH_LANEQ_V:%.*]] = bitcast <8 x i8> [[TMP0]] to <2 x i32>
  // LLVM: [[VQRDMULH_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQRDMULH_LANEQ_V2:%.*]] = call <2 x i32> @llvm.aarch64.neon.sqrdmulh.laneq.v2i32.v4i32(<2 x i32> [[VQRDMULH_LANEQ_V]], <4 x i32> [[VQRDMULH_LANEQ_V1]], i32 3)
  // LLVM: ret <2 x i32> [[VQRDMULH_LANEQ_V2]]
  return vqrdmulh_laneq_s32(a, v, 3);
}

// ALL-LABEL: @test_vqrdmulhq_laneq_s32(
int32x4_t test_vqrdmulhq_laneq_s32(int32x4_t a, int32x4_t v) {
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.sqrdmulh.laneq" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>, !s32i) -> !cir.vector<4 x !s32i>

  // LLVM-SAME: <4 x i32> {{.*}} [[A:%.*]], <4 x i32> {{.*}} [[V:%.*]])
  // LLVM: [[TMP0:%.*]] = bitcast <4 x i32> [[A]] to <16 x i8>
  // LLVM: [[TMP1:%.*]] = bitcast <4 x i32> [[V]] to <16 x i8>
  // LLVM: [[VQRDMULHQ_LANEQ_V:%.*]] = bitcast <16 x i8> [[TMP0]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_LANEQ_V1:%.*]] = bitcast <16 x i8> [[TMP1]] to <4 x i32>
  // LLVM: [[VQRDMULHQ_LANEQ_V2:%.*]] = call <4 x i32> @llvm.aarch64.neon.sqrdmulh.laneq.v4i32.v4i32(<4 x i32> [[VQRDMULHQ_LANEQ_V]], <4 x i32> [[VQRDMULHQ_LANEQ_V1]], i32 3)
  // LLVM: ret <4 x i32> [[VQRDMULHQ_LANEQ_V2]]
  return vqrdmulhq_laneq_s32(a, v, 3);
}
