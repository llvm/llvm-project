// REQUIRES: aarch64-registered-target || arm-registered-target

// FIXME: Remove -fno-clangir-call-conv-lowering from the RUN lines once
// calling-convention lowering is implemented for the NEON tuple types.
// RUN:                   %clang_cc1_cg_arm64_neon           -emit-llvm %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa | FileCheck %s --check-prefixes=ALL,LLVM
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -fclangir -fno-clangir-call-conv-lowering -emit-llvm %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa | FileCheck %s --check-prefixes=ALL,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -fclangir -fno-clangir-call-conv-lowering -emit-cir  %s -disable-O0-optnone |                               FileCheck %s --check-prefixes=ALL,CIR %}

//=============================================================================
// NOTES
//
// Tests for the table lookup intrinsics (vtbl, vtbx, vqtbl and vqtbx).
//
// This file contains tests that were originally located in
//  *  clang/test/CodeGen/AArch64/neon-tbl.c.
//
// ACLE section headings based on v2025Q2 of the ACLE specification:
//  * https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#table-lookup
//
// The arguments of tuple type are passed differently by the ClangIR and
// classic code generation, so the LLVM checks skip the code that unpacks
// them.
//
//=============================================================================

#include <arm_neon.h>

//===------------------------------------------------------===//
// 2.1.12.1 Table lookup
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#table-lookup-1
//===------------------------------------------------------===//

// ALL-LABEL: @test_vtbl1_s8(
int8x8_t test_vtbl1_s8(int8x8_t a, int8x8_t b) {
  // CIR: cir.call @vtbl1_s8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL11_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[VTBL1_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL11_I]]
  return vtbl1_s8(a, b);
}

// ALL-LABEL: @test_vqtbl1_s8(
int8x8_t test_vqtbl1_s8(int8x16_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl1_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[A]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL1_I]]
  return vqtbl1_s8(a, b);
}

// ALL-LABEL: @test_vtbl2_s8(
int8x8_t test_vtbl2_s8(int8x8x2_t a, int8x8_t b) {
  // CIR: cir.call @vtbl2_s8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL13_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[VTBL1_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL13_I]]
  return vtbl2_s8(a, b);
}

// ALL-LABEL: @test_vqtbl2_s8(
int8x8_t test_vqtbl2_s8(int8x16x2_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl2_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL2_I]]
  return vqtbl2_s8(a, b);
}

// ALL-LABEL: @test_vtbl3_s8(
int8x8_t test_vtbl3_s8(int8x8x3_t a, int8x8_t b) {
  // CIR: cir.call @vtbl3_s8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL25_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL26_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> [[VTBL2_I]], <16 x i8> [[VTBL25_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL26_I]]
  return vtbl3_s8(a, b);
}

// ALL-LABEL: @test_vqtbl3_s8(
int8x8_t test_vqtbl3_s8(int8x16x3_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl3_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL3_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl3.v8i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL3_I]]
  return vqtbl3_s8(a, b);
}

// ALL-LABEL: @test_vtbl4_s8(
int8x8_t test_vtbl4_s8(int8x8x4_t a, int8x8_t b) {
  // CIR: cir.call @vtbl4_s8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL27_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL28_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> [[VTBL2_I]], <16 x i8> [[VTBL27_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL28_I]]
  return vtbl4_s8(a, b);
}

// ALL-LABEL: @test_vqtbl4_s8(
int8x8_t test_vqtbl4_s8(int8x16x4_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl4_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL4_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl4.v8i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL4_I]]
  return vqtbl4_s8(a, b);
}

// ALL-LABEL: @test_vqtbl1q_s8(
int8x16_t test_vqtbl1q_s8(int8x16_t a, int8x16_t b) {
  // CIR: cir.call @vqtbl1q_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl1.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL1_I]]
  return vqtbl1q_s8(a, b);
}

// ALL-LABEL: @test_vqtbl2q_s8(
int8x16_t test_vqtbl2q_s8(int8x16x2_t a, int8x16_t b) {
  // CIR: cir.call @vqtbl2q_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: {{.*}}, <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl2.v16i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL2_I]]
  return vqtbl2q_s8(a, b);
}

// ALL-LABEL: @test_vqtbl3q_s8(
int8x16_t test_vqtbl3q_s8(int8x16x3_t a, int8x16_t b) {
  // CIR: cir.call @vqtbl3q_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: {{.*}}, <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL3_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl3.v16i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL3_I]]
  return vqtbl3q_s8(a, b);
}

// ALL-LABEL: @test_vqtbl4q_s8(
int8x16_t test_vqtbl4q_s8(int8x16x4_t a, int8x16_t b) {
  // CIR: cir.call @vqtbl4q_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: {{.*}}, <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL4_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl4.v16i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL4_I]]
  return vqtbl4q_s8(a, b);
}

// ALL-LABEL: @test_vtbx1_s8(
int8x8_t test_vtbx1_s8(int8x8_t a, int8x8_t b, int8x8_t c) {
  // CIR: cir.call @vtbx1_s8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>
  // CIR: cir.vec.splat %{{.*}} : !u8i, !cir.vector<8 x !u8i>
  // CIR: cir.vec.cmp(ge, %{{.*}}, %{{.*}}) : !cir.vector<8 x !u8i>, !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.not %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.or %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]], <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = shufflevector <8 x i8> [[B]], <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL11_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[VTBL1_I]], <8 x i8> [[C]])
  // LLVM: [[TMP0:%.*]] = icmp uge <8 x i8> [[C]], splat (i8 8)
  // LLVM: [[TMP1:%.*]] = sext <8 x i1> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = and <8 x i8> [[TMP1]], [[A]]
  // LLVM: [[TMP3:%.*]] = xor <8 x i8> [[TMP1]], splat (i8 -1)
  // LLVM: [[TMP4:%.*]] = and <8 x i8> [[TMP3]], [[VTBL11_I]]
  // LLVM: [[VTBX_I:%.*]] = or <8 x i8> [[TMP2]], [[TMP4]]
  // LLVM: ret <8 x i8> [[VTBX_I]]
  return vtbx1_s8(a, b, c);
}

// ALL-LABEL: @test_vtbl1_u8(
uint8x8_t test_vtbl1_u8(uint8x8_t a, uint8x8_t b) {
  // CIR: cir.call @vtbl1_u8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL11_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[VTBL1_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL11_I]]
  return vtbl1_u8(a, b);
}

// ALL-LABEL: @test_vqtbl1_u8(
uint8x8_t test_vqtbl1_u8(uint8x16_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl1_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[A]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL1_I]]
  return vqtbl1_u8(a, b);
}

// ALL-LABEL: @test_vtbl2_u8(
uint8x8_t test_vtbl2_u8(uint8x8x2_t a, uint8x8_t b) {
  // CIR: cir.call @vtbl2_u8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL13_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[VTBL1_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL13_I]]
  return vtbl2_u8(a, b);
}

// ALL-LABEL: @test_vqtbl2_u8(
uint8x8_t test_vqtbl2_u8(uint8x16x2_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl2_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL2_I]]
  return vqtbl2_u8(a, b);
}

// ALL-LABEL: @test_vtbl3_u8(
uint8x8_t test_vtbl3_u8(uint8x8x3_t a, uint8x8_t b) {
  // CIR: cir.call @vtbl3_u8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL25_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL26_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> [[VTBL2_I]], <16 x i8> [[VTBL25_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL26_I]]
  return vtbl3_u8(a, b);
}

// ALL-LABEL: @test_vqtbl3_u8(
uint8x8_t test_vqtbl3_u8(uint8x16x3_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl3_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL3_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl3.v8i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL3_I]]
  return vqtbl3_u8(a, b);
}

// ALL-LABEL: @test_vtbl4_u8(
uint8x8_t test_vtbl4_u8(uint8x8x4_t a, uint8x8_t b) {
  // CIR: cir.call @vtbl4_u8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL27_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL28_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> [[VTBL2_I]], <16 x i8> [[VTBL27_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL28_I]]
  return vtbl4_u8(a, b);
}

// ALL-LABEL: @test_vqtbl4_u8(
uint8x8_t test_vqtbl4_u8(uint8x16x4_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl4_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL4_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl4.v8i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL4_I]]
  return vqtbl4_u8(a, b);
}

// ALL-LABEL: @test_vqtbl1q_u8(
uint8x16_t test_vqtbl1q_u8(uint8x16_t a, uint8x16_t b) {
  // CIR: cir.call @vqtbl1q_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl1.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL1_I]]
  return vqtbl1q_u8(a, b);
}

// ALL-LABEL: @test_vqtbl2q_u8(
uint8x16_t test_vqtbl2q_u8(uint8x16x2_t a, uint8x16_t b) {
  // CIR: cir.call @vqtbl2q_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: {{.*}}, <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl2.v16i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL2_I]]
  return vqtbl2q_u8(a, b);
}

// ALL-LABEL: @test_vqtbl3q_u8(
uint8x16_t test_vqtbl3q_u8(uint8x16x3_t a, uint8x16_t b) {
  // CIR: cir.call @vqtbl3q_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: {{.*}}, <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL3_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl3.v16i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL3_I]]
  return vqtbl3q_u8(a, b);
}

// ALL-LABEL: @test_vqtbl4q_u8(
uint8x16_t test_vqtbl4q_u8(uint8x16x4_t a, uint8x16_t b) {
  // CIR: cir.call @vqtbl4q_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: {{.*}}, <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL4_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl4.v16i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL4_I]]
  return vqtbl4q_u8(a, b);
}

// ALL-LABEL: @test_vtbx1_u8(
uint8x8_t test_vtbx1_u8(uint8x8_t a, uint8x8_t b, uint8x8_t c) {
  // CIR: cir.call @vtbx1_u8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>
  // CIR: cir.vec.splat %{{.*}} : !u8i, !cir.vector<8 x !u8i>
  // CIR: cir.vec.cmp(ge, %{{.*}}, %{{.*}}) : !cir.vector<8 x !u8i>, !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !u8i>
  // CIR: cir.not %{{.*}} : !cir.vector<8 x !u8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !u8i>
  // CIR: cir.or %{{.*}}, %{{.*}} : !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]], <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = shufflevector <8 x i8> [[B]], <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL11_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[VTBL1_I]], <8 x i8> [[C]])
  // LLVM: [[TMP0:%.*]] = icmp uge <8 x i8> [[C]], splat (i8 8)
  // LLVM: [[TMP1:%.*]] = sext <8 x i1> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = and <8 x i8> [[TMP1]], [[A]]
  // LLVM: [[TMP3:%.*]] = xor <8 x i8> [[TMP1]], splat (i8 -1)
  // LLVM: [[TMP4:%.*]] = and <8 x i8> [[TMP3]], [[VTBL11_I]]
  // LLVM: [[VTBX_I:%.*]] = or <8 x i8> [[TMP2]], [[TMP4]]
  // LLVM: ret <8 x i8> [[VTBX_I]]
  return vtbx1_u8(a, b, c);
}

// ALL-LABEL: @test_vtbl1_p8(
poly8x8_t test_vtbl1_p8(poly8x8_t a, uint8x8_t b) {
  // CIR: cir.call @vtbl1_p8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = shufflevector <8 x i8> [[A]], <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL11_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[VTBL1_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL11_I]]
  return vtbl1_p8(a, b);
}

// ALL-LABEL: @test_vqtbl1_p8(
poly8x8_t test_vqtbl1_p8(poly8x16_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl1_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[A]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL1_I]]
  return vqtbl1_p8(a, b);
}

// ALL-LABEL: @test_vtbl2_p8(
poly8x8_t test_vtbl2_p8(poly8x8x2_t a, uint8x8_t b) {
  // CIR: cir.call @vtbl2_p8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL13_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[VTBL1_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL13_I]]
  return vtbl2_p8(a, b);
}

// ALL-LABEL: @test_vqtbl2_p8(
poly8x8_t test_vqtbl2_p8(poly8x16x2_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl2_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL2_I]]
  return vqtbl2_p8(a, b);
}

// ALL-LABEL: @test_vtbl3_p8(
poly8x8_t test_vtbl3_p8(poly8x8x3_t a, uint8x8_t b) {
  // CIR: cir.call @vtbl3_p8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL25_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL26_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> [[VTBL2_I]], <16 x i8> [[VTBL25_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL26_I]]
  return vtbl3_p8(a, b);
}

// ALL-LABEL: @test_vqtbl3_p8(
poly8x8_t test_vqtbl3_p8(poly8x16x3_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl3_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL3_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl3.v8i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL3_I]]
  return vqtbl3_p8(a, b);
}

// ALL-LABEL: @test_vtbl4_p8(
poly8x8_t test_vtbl4_p8(poly8x8x4_t a, uint8x8_t b) {
  // CIR: cir.call @vtbl4_p8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL27_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL28_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> [[VTBL2_I]], <16 x i8> [[VTBL27_I]], <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL28_I]]
  return vtbl4_p8(a, b);
}

// ALL-LABEL: @test_vqtbl4_p8(
poly8x8_t test_vqtbl4_p8(poly8x16x4_t a, uint8x8_t b) {
  // CIR: cir.call @vqtbl4_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: {{.*}}, <8 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL4_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl4.v8i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[B]])
  // LLVM: ret <8 x i8> [[VTBL4_I]]
  return vqtbl4_p8(a, b);
}

// ALL-LABEL: @test_vqtbl1q_p8(
poly8x16_t test_vqtbl1q_p8(poly8x16_t a, uint8x16_t b) {
  // CIR: cir.call @vqtbl1q_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl1.v16i8(<16 x i8> [[A]], <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL1_I]]
  return vqtbl1q_p8(a, b);
}

// ALL-LABEL: @test_vqtbl2q_p8(
poly8x16_t test_vqtbl2q_p8(poly8x16x2_t a, uint8x16_t b) {
  // CIR: cir.call @vqtbl2q_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: {{.*}}, <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl2.v16i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL2_I]]
  return vqtbl2q_p8(a, b);
}

// ALL-LABEL: @test_vqtbl3q_p8(
poly8x16_t test_vqtbl3q_p8(poly8x16x3_t a, uint8x16_t b) {
  // CIR: cir.call @vqtbl3q_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: {{.*}}, <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL3_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl3.v16i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL3_I]]
  return vqtbl3q_p8(a, b);
}

// ALL-LABEL: @test_vqtbl4q_p8(
poly8x16_t test_vqtbl4q_p8(poly8x16x4_t a, uint8x16_t b) {
  // CIR: cir.call @vqtbl4q_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: {{.*}}, <16 x i8> {{.*}} [[B:%.*]])
  // LLVM: [[VTBL4_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbl4.v16i8(<16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[B]])
  // LLVM: ret <16 x i8> [[VTBL4_I]]
  return vqtbl4q_p8(a, b);
}

// ALL-LABEL: @test_vtbx1_p8(
poly8x8_t test_vtbx1_p8(poly8x8_t a, poly8x8_t b, uint8x8_t c) {
  // CIR: cir.call @vtbx1_p8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl1" %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>
  // CIR: cir.vec.splat %{{.*}} : !u8i, !cir.vector<8 x !u8i>
  // CIR: cir.vec.cmp(ge, %{{.*}}, %{{.*}}) : !cir.vector<8 x !u8i>, !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.not %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.or %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <8 x i8> {{.*}} [[B:%.*]], <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBL1_I:%.*]] = shufflevector <8 x i8> [[B]], <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL11_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl1.v8i8(<16 x i8> [[VTBL1_I]], <8 x i8> [[C]])
  // LLVM: [[TMP0:%.*]] = icmp uge <8 x i8> [[C]], splat (i8 8)
  // LLVM: [[TMP1:%.*]] = sext <8 x i1> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = and <8 x i8> [[TMP1]], [[A]]
  // LLVM: [[TMP3:%.*]] = xor <8 x i8> [[TMP1]], splat (i8 -1)
  // LLVM: [[TMP4:%.*]] = and <8 x i8> [[TMP3]], [[VTBL11_I]]
  // LLVM: [[VTBX_I:%.*]] = or <8 x i8> [[TMP2]], [[TMP4]]
  // LLVM: ret <8 x i8> [[VTBX_I]]
  return vtbx1_p8(a, b, c);
}

//===------------------------------------------------------===//
// 2.1.12.2 Extended table lookup
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#extended-table-lookup
//===------------------------------------------------------===//

// ALL-LABEL: @test_vtbx2_s8(
int8x8_t test_vtbx2_s8(int8x8_t a, int8x8x2_t b, int8x8_t c) {
  // CIR: cir.call @vtbx2_s8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx1" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX1_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBX13_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx1.v8i8(<8 x i8> [[A]], <16 x i8> [[VTBX1_I]], <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX13_I]]
  return vtbx2_s8(a, b, c);
}

// ALL-LABEL: @test_vtbx3_s8(
int8x8_t test_vtbx3_s8(int8x8_t a, int8x8x3_t b, int8x8_t c) {
  // CIR: cir.call @vtbx3_s8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>
  // CIR: cir.vec.splat %{{.*}} : !u8i, !cir.vector<8 x !u8i>
  // CIR: cir.vec.cmp(ge, %{{.*}}, %{{.*}}) : !cir.vector<8 x !u8i>, !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.not %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.or %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL25_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL26_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> [[VTBL2_I]], <16 x i8> [[VTBL25_I]], <8 x i8> [[C]])
  // LLVM: [[TMP0:%.*]] = icmp uge <8 x i8> [[C]], splat (i8 24)
  // LLVM: [[TMP1:%.*]] = sext <8 x i1> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = and <8 x i8> [[TMP1]], [[A]]
  // LLVM: [[TMP3:%.*]] = xor <8 x i8> [[TMP1]], splat (i8 -1)
  // LLVM: [[TMP4:%.*]] = and <8 x i8> [[TMP3]], [[VTBL26_I]]
  // LLVM: [[VTBX_I:%.*]] = or <8 x i8> [[TMP2]], [[TMP4]]
  // LLVM: ret <8 x i8> [[VTBX_I]]
  return vtbx3_s8(a, b, c);
}

// ALL-LABEL: @test_vtbx4_s8(
int8x8_t test_vtbx4_s8(int8x8_t a, int8x8x4_t b, int8x8_t c) {
  // CIR: cir.call @vtbx4_s8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx2" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBX27_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBX28_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx2.v8i8(<8 x i8> [[A]], <16 x i8> [[VTBX2_I]], <16 x i8> [[VTBX27_I]], <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX28_I]]
  return vtbx4_s8(a, b, c);
}

// ALL-LABEL: @test_vqtbx1_s8(
int8x8_t test_vqtbx1_s8(int8x8_t a, int8x16_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx1_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx1" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]], <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX1_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx1.v8i8(<8 x i8> [[A]], <16 x i8> [[B]], <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX1_I]]
  return vqtbx1_s8(a, b, c);
}

// ALL-LABEL: @test_vqtbx2_s8(
int8x8_t test_vqtbx2_s8(int8x8_t a, int8x16x2_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx2_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx2" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX2_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx2.v8i8(<8 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX2_I]]
  return vqtbx2_s8(a, b, c);
}

// ALL-LABEL: @test_vqtbx3_s8(
int8x8_t test_vqtbx3_s8(int8x8_t a, int8x16x3_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx3_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX3_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx3.v8i8(<8 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX3_I]]
  return vqtbx3_s8(a, b, c);
}

// ALL-LABEL: @test_vqtbx4_s8(
int8x8_t test_vqtbx4_s8(int8x8_t a, int8x16x4_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx4_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX4_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx4.v8i8(<8 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX4_I]]
  return vqtbx4_s8(a, b, c);
}

// ALL-LABEL: @test_vqtbx1q_s8(
int8x16_t test_vqtbx1q_s8(int8x16_t a, int8x16_t b, uint8x16_t c) {
  // CIR: cir.call @vqtbx1q_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx1" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]], <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX1_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx1.v16i8(<16 x i8> [[A]], <16 x i8> [[B]], <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX1_I]]
  return vqtbx1q_s8(a, b, c);
}

// ALL-LABEL: @test_vqtbx2q_s8(
int8x16_t test_vqtbx2q_s8(int8x16_t a, int8x16x2_t b, int8x16_t c) {
  // CIR: cir.call @vqtbx2q_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx2" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], {{.*}}, <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX2_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx2.v16i8(<16 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX2_I]]
  return vqtbx2q_s8(a, b, c);
}

// ALL-LABEL: @test_vqtbx3q_s8(
int8x16_t test_vqtbx3q_s8(int8x16_t a, int8x16x3_t b, int8x16_t c) {
  // CIR: cir.call @vqtbx3q_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], {{.*}}, <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX3_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx3.v16i8(<16 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX3_I]]
  return vqtbx3q_s8(a, b, c);
}

// ALL-LABEL: @test_vqtbx4q_s8(
int8x16_t test_vqtbx4q_s8(int8x16_t a, int8x16x4_t b, int8x16_t c) {
  // CIR: cir.call @vqtbx4q_s8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], {{.*}}, <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX4_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx4.v16i8(<16 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX4_I]]
  return vqtbx4q_s8(a, b, c);
}

// ALL-LABEL: @test_vtbx2_u8(
uint8x8_t test_vtbx2_u8(uint8x8_t a, uint8x8x2_t b, uint8x8_t c) {
  // CIR: cir.call @vtbx2_u8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx1" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX1_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBX13_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx1.v8i8(<8 x i8> [[A]], <16 x i8> [[VTBX1_I]], <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX13_I]]
  return vtbx2_u8(a, b, c);
}

// ALL-LABEL: @test_vtbx3_u8(
uint8x8_t test_vtbx3_u8(uint8x8_t a, uint8x8x3_t b, uint8x8_t c) {
  // CIR: cir.call @vtbx3_u8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>
  // CIR: cir.vec.splat %{{.*}} : !u8i, !cir.vector<8 x !u8i>
  // CIR: cir.vec.cmp(ge, %{{.*}}, %{{.*}}) : !cir.vector<8 x !u8i>, !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !u8i>
  // CIR: cir.not %{{.*}} : !cir.vector<8 x !u8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !u8i>
  // CIR: cir.or %{{.*}}, %{{.*}} : !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL25_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL26_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> [[VTBL2_I]], <16 x i8> [[VTBL25_I]], <8 x i8> [[C]])
  // LLVM: [[TMP0:%.*]] = icmp uge <8 x i8> [[C]], splat (i8 24)
  // LLVM: [[TMP1:%.*]] = sext <8 x i1> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = and <8 x i8> [[TMP1]], [[A]]
  // LLVM: [[TMP3:%.*]] = xor <8 x i8> [[TMP1]], splat (i8 -1)
  // LLVM: [[TMP4:%.*]] = and <8 x i8> [[TMP3]], [[VTBL26_I]]
  // LLVM: [[VTBX_I:%.*]] = or <8 x i8> [[TMP2]], [[TMP4]]
  // LLVM: ret <8 x i8> [[VTBX_I]]
  return vtbx3_u8(a, b, c);
}

// ALL-LABEL: @test_vtbx4_u8(
uint8x8_t test_vtbx4_u8(uint8x8_t a, uint8x8x4_t b, uint8x8_t c) {
  // CIR: cir.call @vtbx4_u8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx2" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBX27_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBX28_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx2.v8i8(<8 x i8> [[A]], <16 x i8> [[VTBX2_I]], <16 x i8> [[VTBX27_I]], <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX28_I]]
  return vtbx4_u8(a, b, c);
}

// ALL-LABEL: @test_vqtbx1_u8(
uint8x8_t test_vqtbx1_u8(uint8x8_t a, uint8x16_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx1_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx1" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]], <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX1_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx1.v8i8(<8 x i8> [[A]], <16 x i8> [[B]], <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX1_I]]
  return vqtbx1_u8(a, b, c);
}

// ALL-LABEL: @test_vqtbx2_u8(
uint8x8_t test_vqtbx2_u8(uint8x8_t a, uint8x16x2_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx2_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx2" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX2_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx2.v8i8(<8 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX2_I]]
  return vqtbx2_u8(a, b, c);
}

// ALL-LABEL: @test_vqtbx3_u8(
uint8x8_t test_vqtbx3_u8(uint8x8_t a, uint8x16x3_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx3_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX3_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx3.v8i8(<8 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX3_I]]
  return vqtbx3_u8(a, b, c);
}

// ALL-LABEL: @test_vqtbx4_u8(
uint8x8_t test_vqtbx4_u8(uint8x8_t a, uint8x16x4_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx4_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !u8i>) -> !cir.vector<8 x !u8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX4_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx4.v8i8(<8 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX4_I]]
  return vqtbx4_u8(a, b, c);
}

// ALL-LABEL: @test_vqtbx1q_u8(
uint8x16_t test_vqtbx1q_u8(uint8x16_t a, uint8x16_t b, uint8x16_t c) {
  // CIR: cir.call @vqtbx1q_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx1" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]], <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX1_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx1.v16i8(<16 x i8> [[A]], <16 x i8> [[B]], <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX1_I]]
  return vqtbx1q_u8(a, b, c);
}

// ALL-LABEL: @test_vqtbx2q_u8(
uint8x16_t test_vqtbx2q_u8(uint8x16_t a, uint8x16x2_t b, uint8x16_t c) {
  // CIR: cir.call @vqtbx2q_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx2" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], {{.*}}, <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX2_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx2.v16i8(<16 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX2_I]]
  return vqtbx2q_u8(a, b, c);
}

// ALL-LABEL: @test_vqtbx3q_u8(
uint8x16_t test_vqtbx3q_u8(uint8x16_t a, uint8x16x3_t b, uint8x16_t c) {
  // CIR: cir.call @vqtbx3q_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], {{.*}}, <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX3_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx3.v16i8(<16 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX3_I]]
  return vqtbx3q_u8(a, b, c);
}

// ALL-LABEL: @test_vqtbx4q_u8(
uint8x16_t test_vqtbx4q_u8(uint8x16_t a, uint8x16x4_t b, uint8x16_t c) {
  // CIR: cir.call @vqtbx4q_u8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !u8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !u8i>) -> !cir.vector<16 x !u8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], {{.*}}, <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX4_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx4.v16i8(<16 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX4_I]]
  return vqtbx4q_u8(a, b, c);
}

// ALL-LABEL: @test_vtbx2_p8(
poly8x8_t test_vtbx2_p8(poly8x8_t a, poly8x8x2_t b, uint8x8_t c) {
  // CIR: cir.call @vtbx2_p8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx1" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX1_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBX13_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx1.v8i8(<8 x i8> [[A]], <16 x i8> [[VTBX1_I]], <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX13_I]]
  return vtbx2_p8(a, b, c);
}

// ALL-LABEL: @test_vtbx3_p8(
poly8x8_t test_vtbx3_p8(poly8x8_t a, poly8x8x3_t b, uint8x8_t c) {
  // CIR: cir.call @vtbx3_p8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbl2" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>
  // CIR: cir.vec.splat %{{.*}} : !u8i, !cir.vector<8 x !u8i>
  // CIR: cir.vec.cmp(ge, %{{.*}}, %{{.*}}) : !cir.vector<8 x !u8i>, !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.not %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.and %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>
  // CIR: cir.or %{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBL2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL25_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> zeroinitializer, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBL26_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbl2.v8i8(<16 x i8> [[VTBL2_I]], <16 x i8> [[VTBL25_I]], <8 x i8> [[C]])
  // LLVM: [[TMP0:%.*]] = icmp uge <8 x i8> [[C]], splat (i8 24)
  // LLVM: [[TMP1:%.*]] = sext <8 x i1> [[TMP0]] to <8 x i8>
  // LLVM: [[TMP2:%.*]] = and <8 x i8> [[TMP1]], [[A]]
  // LLVM: [[TMP3:%.*]] = xor <8 x i8> [[TMP1]], splat (i8 -1)
  // LLVM: [[TMP4:%.*]] = and <8 x i8> [[TMP3]], [[VTBL26_I]]
  // LLVM: [[VTBX_I:%.*]] = or <8 x i8> [[TMP2]], [[TMP4]]
  // LLVM: ret <8 x i8> [[VTBX_I]]
  return vtbx3_p8(a, b, c);
}

// ALL-LABEL: @test_vtbx4_p8(
poly8x8_t test_vtbx4_p8(poly8x8_t a, poly8x8x4_t b, uint8x8_t c) {
  // CIR: cir.call @vtbx4_p8(
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.vec.shuffle(%{{.*}}, %{{.*}} : !cir.vector<8 x !s8i>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i, #cir.int<4> : !s32i, #cir.int<5> : !s32i, #cir.int<6> : !s32i, #cir.int<7> : !s32i, #cir.int<8> : !s32i, #cir.int<9> : !s32i, #cir.int<10> : !s32i, #cir.int<11> : !s32i, #cir.int<12> : !s32i, #cir.int<13> : !s32i, #cir.int<14> : !s32i, #cir.int<15> : !s32i] : !cir.vector<16 x !s8i>
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx2" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX2_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBX27_I:%.*]] = shufflevector <8 x i8> {{%.*}}, <8 x i8> {{%.*}}, <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  // LLVM: [[VTBX28_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx2.v8i8(<8 x i8> [[A]], <16 x i8> [[VTBX2_I]], <16 x i8> [[VTBX27_I]], <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX28_I]]
  return vtbx4_p8(a, b, c);
}

// ALL-LABEL: @test_vqtbx1_p8(
poly8x8_t test_vqtbx1_p8(poly8x8_t a, uint8x16_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx1_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx1" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]], <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX1_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx1.v8i8(<8 x i8> [[A]], <16 x i8> [[B]], <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX1_I]]
  return vqtbx1_p8(a, b, c);
}

// ALL-LABEL: @test_vqtbx2_p8(
poly8x8_t test_vqtbx2_p8(poly8x8_t a, poly8x16x2_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx2_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx2" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX2_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx2.v8i8(<8 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX2_I]]
  return vqtbx2_p8(a, b, c);
}

// ALL-LABEL: @test_vqtbx3_p8(
poly8x8_t test_vqtbx3_p8(poly8x8_t a, poly8x16x3_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx3_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX3_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx3.v8i8(<8 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX3_I]]
  return vqtbx3_p8(a, b, c);
}

// ALL-LABEL: @test_vqtbx4_p8(
poly8x8_t test_vqtbx4_p8(poly8x8_t a, poly8x16x4_t b, uint8x8_t c) {
  // CIR: cir.call @vqtbx4_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<8 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<8 x !s8i>) -> !cir.vector<8 x !s8i>

  // LLVM-SAME: <8 x i8> {{.*}} [[A:%.*]], {{.*}}, <8 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX4_I:%.*]] = call <8 x i8> @llvm.aarch64.neon.tbx4.v8i8(<8 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <8 x i8> [[C]])
  // LLVM: ret <8 x i8> [[VTBX4_I]]
  return vqtbx4_p8(a, b, c);
}

// ALL-LABEL: @test_vqtbx1q_p8(
poly8x16_t test_vqtbx1q_p8(poly8x16_t a, uint8x16_t b, uint8x16_t c) {
  // CIR: cir.call @vqtbx1q_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx1" %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], <16 x i8> {{.*}} [[B:%.*]], <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX1_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx1.v16i8(<16 x i8> [[A]], <16 x i8> [[B]], <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX1_I]]
  return vqtbx1q_p8(a, b, c);
}

// ALL-LABEL: @test_vqtbx2q_p8(
poly8x16_t test_vqtbx2q_p8(poly8x16_t a, poly8x16x2_t b, uint8x16_t c) {
  // CIR: cir.call @vqtbx2q_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx2" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], {{.*}}, <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX2_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx2.v16i8(<16 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX2_I]]
  return vqtbx2q_p8(a, b, c);
}

// ALL-LABEL: @test_vqtbx3q_p8(
poly8x16_t test_vqtbx3q_p8(poly8x16_t a, poly8x16x3_t b, uint8x16_t c) {
  // CIR: cir.call @vqtbx3q_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx3" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], {{.*}}, <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX3_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx3.v16i8(<16 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX3_I]]
  return vqtbx3q_p8(a, b, c);
}

// ALL-LABEL: @test_vqtbx4q_p8(
poly8x16_t test_vqtbx4q_p8(poly8x16_t a, poly8x16x4_t b, uint8x16_t c) {
  // CIR: cir.call @vqtbx4q_p8(
  // CIR: cir.call_llvm_intrinsic "aarch64.neon.tbx4" %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : (!cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>, !cir.vector<16 x !s8i>) -> !cir.vector<16 x !s8i>

  // LLVM-SAME: <16 x i8> {{.*}} [[A:%.*]], {{.*}}, <16 x i8> {{.*}} [[C:%.*]])
  // LLVM: [[VTBX4_I:%.*]] = call <16 x i8> @llvm.aarch64.neon.tbx4.v16i8(<16 x i8> [[A]], <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> {{%.*}}, <16 x i8> [[C]])
  // LLVM: ret <16 x i8> [[VTBX4_I]]
  return vqtbx4q_p8(a, b, c);
}
