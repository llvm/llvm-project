// REQUIRES: aarch64-registered-target

// RUN:                   %clang_cc1_cg_arm64_neon -target-feature +fullfp16           -emit-llvm  %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa             | FileCheck %s --check-prefixes=ALL,LLVM
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -target-feature +fullfp16 -fclangir -emit-llvm  %s -disable-O0-optnone | opt -S -passes=mem2reg,sroa,simplifycfg | FileCheck %s --check-prefixes=ALL,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_neon -target-feature +fullfp16 -fclangir -emit-cir   %s -disable-O0-optnone |                                           FileCheck %s --check-prefixes=ALL,CIR %}

//=============================================================================
// NOTES
//
// Tests for unconstrained intrinsics that require the fullfp16 extension.
//
// This file contains tests that were originally located in
//  *  clang/test/CodeGen/AArch64/v8.2a-fp16-intrinsics.c
//  *  clang/test/CodeGen/AArch64/v8.2a-neon-intrinsics.c
// The main difference is the use of RUN lines that enable ClangIR lowering;
// therefore only builtins currently supported by ClangIR are tested here.
// Once ClangIR support is complete, this file is intended to replace the
// original test file.
//
// These intrinsics expand to code containing multiple compound and declaration
// statements rather than just plain function calls, which leads to:
//  * "scopes" at the CIR level, and then
//  * redundant branches at the LLVM IR level.  
// The default lowering path never generates those redundant LLVM IR branches,
// hence for CIR we use `opt -passes=simplifycfg` to reduce the control flow
// and to make LLVM IR match for all paths.
//
// The vector intrinsics in arm_neon.h pass their arguments through
// `__builtin_bit_cast`, which stores and reloads them with different types.
// `opt -passes=sroa` replaces those temporaries with bitcasts so that the
// checks can follow each function argument to the intrinsic call.
//
// ACLE section headings based on v2025Q2 of the ACLE specification:
//  * https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#bitwise-equal-to-zero
//
// TODO: Remove `-simplifycfg` once CIR lowering includes the relevant
//       optimizations to reduce the CFG.
//=============================================================================

#include <arm_fp16.h>
#include <arm_neon.h>

//===------------------------------------------------------===//
// 2.5.1.5.  Addition
//===------------------------------------------------------===//
// ALL-LABEL: @test_vaddh_f16(
float16_t test_vaddh_f16(float16_t a, float16_t b) {
// CIR: {{%.*}} = cir.fadd {{%.*}}, {{%.*}} : !cir.f16

// LLVM-SAME: half {{.*}} [[A:%.*]], half{{.*}} [[B:%.*]]) {{.*}} {
// LLVM:  [[ADD:%.*]] = fadd half [[A]], [[B]]
// LLVM:  ret half [[ADD]]
  return vaddh_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.10.1.  Subtraction
//===------------------------------------------------------===//
// ALL-LABEL: @test_vsubh_f16(
float16_t test_vsubh_f16(float16_t a, float16_t b) {
// CIR: {{%.*}} = cir.fsub {{%.*}}, {{%.*}} : !cir.f16

// LLVM-SAME: half {{.*}} [[A:%.]], half {{.*}} [[B:%.]]) {{.*}} {
// LLVM:  [[SUB:%.*]] = fsub half [[A]], [[B]]
// LLVM:  ret half [[SUB]]
  return vsubh_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.1.9.1.  Multiplication
//===------------------------------------------------------===//
// ALL-LABEL: @test_vmulh_f16(
float16_t test_vmulh_f16(float16_t a, float16_t b) {
// CIR: {{%.*}} = cir.fmul {{%.*}}, {{%.*}} : !cir.f16

// LLVM-SAME: half {{.*}} [[A:%.]], half {{.*}} [[B:%.]]) {{.*}} {
// LLVM:  [[MUL:%.*]] = fmul half [[A]], [[B]]
// LLVM:  ret half [[MUL]]
  return vmulh_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.1.6.  Division
//===------------------------------------------------------===//
// ALL-LABEL: @test_vdivh_f16(
float16_t test_vdivh_f16(float16_t a, float16_t b) {
// CIR: {{%.*}} = cir.fdiv {{%.*}}, {{%.*}} : !cir.f16

// LLVM-SAME: half {{.*}} [[A:%.]], half {{.*}} [[B:%.]]) {{.*}} {
// LLVM:  [[DIV:%.*]] = fdiv half [[A]], [[B]]
// LLVM:  ret half [[DIV]]
  return vdivh_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.1.7.  Maximum
//===------------------------------------------------------===//
// ALL-LABEL: test_vmaxh_f16
float16_t test_vmaxh_f16(float16_t a, float16_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.fmax"

// LLVM-SAME: half {{.*}} [[A:%.]], half {{.*}} [[B:%.]]) {{.*}} {
// LLVM:  [[MAX:%.*]] = call half @llvm.aarch64.neon.fmax.f16(half [[A]], half [[B]])
// LLVM:  ret half [[MAX]]
  return vmaxh_f16(a, b);
}

// ALL-LABEL: test_vmaxnmh_f16
float16_t test_vmaxnmh_f16(float16_t a, float16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fmaxnm"

// LLVM-SAME: half {{.*}} [[A:%.]], half {{.*}} [[B:%.]]) {{.*}} {
// LLVM:  [[MAX:%.*]] = call half @llvm.aarch64.neon.fmaxnm.f16(half [[A]], half [[B]])
// LLVM:  ret half [[MAX]]
  return vmaxnmh_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.1.8.  Mimimum
//===------------------------------------------------------===//
// ALL-LABEL: test_vminh_f16
float16_t test_vminh_f16(float16_t a, float16_t b) {
// CIR: {{%.*}} = cir.call_llvm_intrinsic "aarch64.neon.fmin"

// LLVM-SAME: half {{.*}} [[A:%.]], half {{.*}} [[B:%.]]) {{.*}} {
// LLVM:  [[MIN:%.*]] = call half @llvm.aarch64.neon.fmin.f16(half [[A]], half [[B]])
// LLVM:  ret half [[MIN]]
  return vminh_f16(a, b);
}

// ALL-LABEL: test_vminnmh_f16
float16_t test_vminnmh_f16(float16_t a, float16_t b) {
// CIR:  cir.call_llvm_intrinsic "aarch64.neon.fminnm"

// LLVM-SAME: half {{.*}} [[A:%.]], half {{.*}} [[B:%.]]) {{.*}} {
// LLVM:  [[MIN:%.*]] = call half @llvm.aarch64.neon.fminnm.f16(half [[A]], half [[B]])
// LLVM:  ret half [[MIN]]
  return vminnmh_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.2.1.  Bitwise equal to zero
//===------------------------------------------------------===//
// ALL-LABEL: test_vceqzh_f16
uint16_t test_vceqzh_f16(float16_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp oeq %{{.*}}, [[C_0]] : !cir.f16
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u16i

// LLVM-SAME: (half {{.*}} [[A:%.*]])
// LLVM:  [[TMP1:%.*]] = fcmp oeq half [[A]], 0.000000e+00
// LLVM:  [[TMP2:%.*]] = sext i1 [[TMP1]] to i16
// LLVM:  ret i16 [[TMP2]]
  return vceqzh_f16(a);
}

//===------------------------------------------------------===//
// ALL-LABEL: test_vcgezh_f16
uint16_t test_vcgezh_f16(float16_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp oge %{{.*}}, [[C_0]] : !cir.f16
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u16i

// LLVM-SAME: (half {{.*}} [[A:%.*]])
// LLVM:  [[TMP1:%.*]] = fcmp oge half [[A]], 0.000000e+00
// LLVM:  [[TMP2:%.*]] = sext i1 [[TMP1]] to i16
// LLVM:  ret i16 [[TMP2]]
  return vcgezh_f16(a);
}

//===------------------------------------------------------===//
// ALL-LABEL: test_vclezh_f16
uint16_t test_vclezh_f16(float16_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp ole %{{.*}}, [[C_0]] : !cir.f16
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u16i

// LLVM-SAME: (half {{.*}} [[A:%.*]])
// LLVM:  [[TMP1:%.*]] = fcmp ole half [[A]], 0.000000e+00
// LLVM:  [[TMP2:%.*]] = sext i1 [[TMP1]] to i16
// LLVM:  ret i16 [[TMP2]]
  return vclezh_f16(a);
}

//===------------------------------------------------------===//
// ALL-LABEL: test_vcgtzh_f16
uint16_t test_vcgtzh_f16(float16_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp ogt %{{.*}}, [[C_0]] : !cir.f16
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u16i

// LLVM-SAME: (half {{.*}} [[A:%.*]])
// LLVM:  [[TMP1:%.*]] = fcmp ogt half [[A]], 0.000000e+00
// LLVM:  [[TMP2:%.*]] = sext i1 [[TMP1]] to i16
// LLVM:  ret i16 [[TMP2]]
  return vcgtzh_f16(a);
}

//===------------------------------------------------------===//
// ALL-LABEL: test_vcltzh_f16
uint16_t test_vcltzh_f16(float16_t a) {
// CIR:   [[C_0:%.*]] = cir.const #cir.fp<0.000000e+00>
// CIR:   [[CMP:%.*]] = cir.fcmp olt %{{.*}}, [[C_0]] : !cir.f16
// CIR:   [[RES:%.*]] = cir.cast bool_to_int [[CMP]] : !cir.bool -> !cir.int<s, 1>
// CIR:   cir.cast integral [[RES]] : !cir.int<s, 1> -> !u16i

// LLVM-SAME: (half {{.*}} [[A:%.*]])
// LLVM:  [[TMP1:%.*]] = fcmp olt half [[A]], 0.000000e+00
// LLVM:  [[TMP2:%.*]] = sext i1 [[TMP1]] to i16
// LLVM:  ret i16 [[TMP2]]
  return vcltzh_f16(a);
}

//===------------------------------------------------------===//
// 2.5.1.1.1. Absolute value
//===------------------------------------------------------===//
// ALL-LABEL: @test_vabsh_f16
float16_t test_vabsh_f16(float16_t a) {
// CIR: {{%.*}} = cir.fabs {{%.*}} : !cir.f16

// LLVM-SAME: (half{{.*}} [[A:%.*]])
// LLVM:  [[ABS:%.*]] = call half @llvm.fabs.f16(half [[A]])
// LLVM:  ret half [[ABS]]
  return vabsh_f16(a);
}

//===------------------------------------------------------===//
// 2.5.1.1.2. Absolute difference
//===------------------------------------------------------===//
// ALL-LABEL: test_vabdh_f16
float16_t test_vabdh_f16(float16_t a, float16_t b) {
// CIR:  cir.call_llvm_intrinsic "aarch64.sisd.fabd" {{.*}} -> !cir.f16

// LLVM-SAME: half {{.*}} [[A:%.*]], half {{.*}} [[B:%.*]])
// LLVM:  [[ABD:%.*]] = call half @llvm.aarch64.sisd.fabd.f16(half [[A]], half [[B]])
// LLVM:  ret half [[ABD]]
  return vabdh_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.1.2.1.  Reciprocal estimate
//===------------------------------------------------------===//
// ALL-LABEL: test_vrecpeh_f16
float16_t test_vrecpeh_f16(float16_t a) {
// CIR:  cir.call_llvm_intrinsic "aarch64.neon.frecpe" {{.*}} -> !cir.f16

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM: [[VREC:%.*]] = call half @llvm.aarch64.neon.frecpe.f16(half [[A]])
// LLVM: ret half [[VREC]]
  return vrecpeh_f16(a);
}

// ALL-LABEL: test_vrecpxh_f16
float16_t test_vrecpxh_f16(float16_t a) {
// CIR:  cir.call_llvm_intrinsic "aarch64.neon.frecpx" {{.*}} -> !cir.f16

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM: [[VREC:%.*]] = call half @llvm.aarch64.neon.frecpx.f16(half [[A]])
// LLVM: ret half [[VREC]]
  return vrecpxh_f16(a);
}

// LLVM-LABEL: @test_vrecpe_f16(
// CIR-LABEL: @vrecpe_f16(
float16x4_t test_vrecpe_f16(float16x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.frecpe" %{{.*}} : (!cir.vector<4 x !cir.f16>) -> !cir.vector<4 x !cir.f16>

// LLVM-SAME: <4 x half>{{.*}} [[A:%.*]])
// LLVM:  [[A_I16:%.*]] = bitcast <4 x half> [[A]] to <4 x i16>
// LLVM:  [[A_I8:%.*]] = bitcast <4 x i16> [[A_I16]] to <8 x i8>
// LLVM:  [[A_F16:%.*]] = bitcast <8 x i8> [[A_I8]] to <4 x half>
// LLVM:  [[RES:%.*]] = call <4 x half> @llvm.aarch64.neon.frecpe.v4f16(<4 x half> [[A_F16]])
// LLVM:  ret <4 x half> [[RES]]
  return vrecpe_f16(a);
}

// LLVM-LABEL: @test_vrecpeq_f16(
// CIR-LABEL: @vrecpeq_f16(
float16x8_t test_vrecpeq_f16(float16x8_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.frecpe" %{{.*}} : (!cir.vector<8 x !cir.f16>) -> !cir.vector<8 x !cir.f16>

// LLVM-SAME: <8 x half>{{.*}} [[A:%.*]])
// LLVM:  [[A_I16:%.*]] = bitcast <8 x half> [[A]] to <8 x i16>
// LLVM:  [[A_I8:%.*]] = bitcast <8 x i16> [[A_I16]] to <16 x i8>
// LLVM:  [[A_F16:%.*]] = bitcast <16 x i8> [[A_I8]] to <8 x half>
// LLVM:  [[RES:%.*]] = call <8 x half> @llvm.aarch64.neon.frecpe.v8f16(<8 x half> [[A_F16]])
// LLVM:  ret <8 x half> [[RES]]
  return vrecpeq_f16(a);
}

//===------------------------------------------------------===//
// 2.5.1.2.2.  Reciprocal square-root estimate
//===------------------------------------------------------===//
// ALL-LABEL: test_vrsqrteh_f16
float16_t test_vrsqrteh_f16(float16_t a) {
// CIR:  cir.call_llvm_intrinsic "aarch64.neon.frsqrte" {{.*}} -> !cir.f16

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM:  [[RND:%.*]] = call half @llvm.aarch64.neon.frsqrte.f16(half [[A]])
// LLVM:  ret half [[RND]]
  return vrsqrteh_f16(a);
}

// ALL-LABEL: test_vrsqrtsh_f16
float16_t test_vrsqrtsh_f16(float16_t a, float16_t b) {
// CIR:  cir.call_llvm_intrinsic "aarch64.neon.frsqrts" {{.*}} -> !cir.f16

// LLVM-SAME: half {{.*}} [[A:%.*]], half {{.*}} [[B:%.*]])
// LLVM:  [[RSQRTS:%.*]] = call half @llvm.aarch64.neon.frsqrts.f16(half [[A]], half [[B]])
// LLVM:  ret half [[RSQRTS]]
  return vrsqrtsh_f16(a, b);
}

// LLVM-LABEL: @test_vrsqrte_f16(
// CIR-LABEL: @vrsqrte_f16(
float16x4_t test_vrsqrte_f16(float16x4_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrte" %{{.*}} : (!cir.vector<4 x !cir.f16>) -> !cir.vector<4 x !cir.f16>

// LLVM-SAME: <4 x half>{{.*}} [[A:%.*]])
// LLVM:  [[A_I16:%.*]] = bitcast <4 x half> [[A]] to <4 x i16>
// LLVM:  [[A_I8:%.*]] = bitcast <4 x i16> [[A_I16]] to <8 x i8>
// LLVM:  [[A_F16:%.*]] = bitcast <8 x i8> [[A_I8]] to <4 x half>
// LLVM:  [[RES:%.*]] = call <4 x half> @llvm.aarch64.neon.frsqrte.v4f16(<4 x half> [[A_F16]])
// LLVM:  ret <4 x half> [[RES]]
  return vrsqrte_f16(a);
}

// LLVM-LABEL: @test_vrsqrteq_f16(
// CIR-LABEL: @vrsqrteq_f16(
float16x8_t test_vrsqrteq_f16(float16x8_t a) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrte" %{{.*}} : (!cir.vector<8 x !cir.f16>) -> !cir.vector<8 x !cir.f16>

// LLVM-SAME: <8 x half>{{.*}} [[A:%.*]])
// LLVM:  [[A_I16:%.*]] = bitcast <8 x half> [[A]] to <8 x i16>
// LLVM:  [[A_I8:%.*]] = bitcast <8 x i16> [[A_I16]] to <16 x i8>
// LLVM:  [[A_F16:%.*]] = bitcast <16 x i8> [[A_I8]] to <8 x half>
// LLVM:  [[RES:%.*]] = call <8 x half> @llvm.aarch64.neon.frsqrte.v8f16(<8 x half> [[A_F16]])
// LLVM:  ret <8 x half> [[RES]]
  return vrsqrteq_f16(a);
}

// LLVM-LABEL: @test_vrsqrts_f16(
// CIR-LABEL: @vrsqrts_f16(
float16x4_t test_vrsqrts_f16(float16x4_t a, float16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrts" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.f16>, !cir.vector<4 x !cir.f16>) -> !cir.vector<4 x !cir.f16>

// LLVM-SAME: <4 x half>{{.*}} [[A:%.*]], <4 x half>{{.*}} [[B:%.*]])
// LLVM: [[A_I16:%.*]] = bitcast <4 x half> [[A]] to <4 x i16>
// LLVM: [[B_I16:%.*]] = bitcast <4 x half> [[B]] to <4 x i16>
// LLVM: [[A_I8:%.*]] = bitcast <4 x i16> [[A_I16]] to <8 x i8>
// LLVM: [[B_I8:%.*]] = bitcast <4 x i16> [[B_I16]] to <8 x i8>
// LLVM: [[A_F16:%.*]] = bitcast <8 x i8> [[A_I8]] to <4 x half>
// LLVM: [[B_F16:%.*]] = bitcast <8 x i8> [[B_I8]] to <4 x half>
// LLVM: [[RES:%.*]] = call <4 x half> @llvm.aarch64.neon.frsqrts.v4f16(<4 x half> [[A_F16]], <4 x half> [[B_F16]])
// LLVM: [[RES_I8:%.*]] = bitcast <4 x half> [[RES]] to <8 x i8>
// LLVM: [[RES_I16:%.*]] = bitcast <8 x i8> [[RES_I8]] to <4 x i16>
// LLVM: [[RES_F16:%.*]] = bitcast <4 x i16> [[RES_I16]] to <4 x half>
// LLVM: ret <4 x half> [[RES_F16]]
  return vrsqrts_f16(a, b);
}

// LLVM-LABEL: @test_vrsqrtsq_f16(
// CIR-LABEL: @vrsqrtsq_f16(
float16x8_t test_vrsqrtsq_f16(float16x8_t a, float16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.frsqrts" %{{.*}}, %{{.*}} : (!cir.vector<8 x !cir.f16>, !cir.vector<8 x !cir.f16>) -> !cir.vector<8 x !cir.f16>

// LLVM-SAME: <8 x half>{{.*}} [[A:%.*]], <8 x half>{{.*}} [[B:%.*]])
// LLVM: [[A_I16:%.*]] = bitcast <8 x half> [[A]] to <8 x i16>
// LLVM: [[B_I16:%.*]] = bitcast <8 x half> [[B]] to <8 x i16>
// LLVM: [[A_I8:%.*]] = bitcast <8 x i16> [[A_I16]] to <16 x i8>
// LLVM: [[B_I8:%.*]] = bitcast <8 x i16> [[B_I16]] to <16 x i8>
// LLVM: [[A_F16:%.*]] = bitcast <16 x i8> [[A_I8]] to <8 x half>
// LLVM: [[B_F16:%.*]] = bitcast <16 x i8> [[B_I8]] to <8 x half>
// LLVM: [[RES:%.*]] = call <8 x half> @llvm.aarch64.neon.frsqrts.v8f16(<8 x half> [[A_F16]], <8 x half> [[B_F16]])
// LLVM: [[RES_I8:%.*]] = bitcast <8 x half> [[RES]] to <16 x i8>
// LLVM: [[RES_I16:%.*]] = bitcast <16 x i8> [[RES_I8]] to <8 x i16>
// LLVM: [[RES_F16:%.*]] = bitcast <8 x i16> [[RES_I16]] to <8 x half>
// LLVM: ret <8 x half> [[RES_F16]]
  return vrsqrtsq_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.1.2.3.  Reciprocal step
//===------------------------------------------------------===//
// ALL-LABEL: test_vrecpsh_f16
float16_t test_vrecpsh_f16(float16_t a, float16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.frecps"

// LLVM-SAME: half {{.*}} [[A:%.*]], half {{.*}} [[B:%.*]])
// LLVM: [[RECPS:%.*]] = call half @llvm.aarch64.neon.frecps.f16(half [[A]], half [[B]])
// LLVM: ret half [[RECPS]]
  return vrecpsh_f16(a, b);
}

// LLVM-LABEL: @test_vrecps_f16(
// CIR-LABEL: @vrecps_f16(
float16x4_t test_vrecps_f16(float16x4_t a, float16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.frecps" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.f16>, !cir.vector<4 x !cir.f16>) -> !cir.vector<4 x !cir.f16>

// LLVM-SAME: <4 x half>{{.*}} [[A:%.*]], <4 x half>{{.*}} [[B:%.*]])
// LLVM: [[A_I16:%.*]] = bitcast <4 x half> [[A]] to <4 x i16>
// LLVM: [[B_I16:%.*]] = bitcast <4 x half> [[B]] to <4 x i16>
// LLVM: [[A_I8:%.*]] = bitcast <4 x i16> [[A_I16]] to <8 x i8>
// LLVM: [[B_I8:%.*]] = bitcast <4 x i16> [[B_I16]] to <8 x i8>
// LLVM: [[A_F16:%.*]] = bitcast <8 x i8> [[A_I8]] to <4 x half>
// LLVM: [[B_F16:%.*]] = bitcast <8 x i8> [[B_I8]] to <4 x half>
// LLVM: [[RES:%.*]] = call <4 x half> @llvm.aarch64.neon.frecps.v4f16(<4 x half> [[A_F16]], <4 x half> [[B_F16]])
// LLVM: [[RES_I8:%.*]] = bitcast <4 x half> [[RES]] to <8 x i8>
// LLVM: [[RES_I16:%.*]] = bitcast <8 x i8> [[RES_I8]] to <4 x i16>
// LLVM: [[RES_F16:%.*]] = bitcast <4 x i16> [[RES_I16]] to <4 x half>
// LLVM: ret <4 x half> [[RES_F16]]
  return vrecps_f16(a, b);
}

// LLVM-LABEL: @test_vrecpsq_f16(
// CIR-LABEL: @vrecpsq_f16(
float16x8_t test_vrecpsq_f16(float16x8_t a, float16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.frecps" %{{.*}}, %{{.*}} : (!cir.vector<8 x !cir.f16>, !cir.vector<8 x !cir.f16>) -> !cir.vector<8 x !cir.f16>

// LLVM-SAME: <8 x half>{{.*}} [[A:%.*]], <8 x half>{{.*}} [[B:%.*]])
// LLVM: [[A_I16:%.*]] = bitcast <8 x half> [[A]] to <8 x i16>
// LLVM: [[B_I16:%.*]] = bitcast <8 x half> [[B]] to <8 x i16>
// LLVM: [[A_I8:%.*]] = bitcast <8 x i16> [[A_I16]] to <16 x i8>
// LLVM: [[B_I8:%.*]] = bitcast <8 x i16> [[B_I16]] to <16 x i8>
// LLVM: [[A_F16:%.*]] = bitcast <16 x i8> [[A_I8]] to <8 x half>
// LLVM: [[B_F16:%.*]] = bitcast <16 x i8> [[B_I8]] to <8 x half>
// LLVM: [[RES:%.*]] = call <8 x half> @llvm.aarch64.neon.frecps.v8f16(<8 x half> [[A_F16]], <8 x half> [[B_F16]])
// LLVM: [[RES_I8:%.*]] = bitcast <8 x half> [[RES]] to <16 x i8>
// LLVM: [[RES_I16:%.*]] = bitcast <16 x i8> [[RES_I8]] to <8 x i16>
// LLVM: [[RES_F16:%.*]] = bitcast <8 x i16> [[RES_I16]] to <8 x half>
// LLVM: ret <8 x half> [[RES_F16]]
  return vrecpsq_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.1.3.  Rounding
//===------------------------------------------------------===//
// ALL-LABEL: test_vrndh_f16
float16_t test_vrndh_f16(float16_t a) {
// CIR: cir.trunc

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM:  [[RND:%.*]] =  call half @llvm.trunc.f16(half [[A]])
// LLVM:  ret half [[RND]]
  return vrndh_f16(a);
}

// ALL-LABEL: test_vrndah_f16
float16_t test_vrndah_f16(float16_t a) {
// CIR: cir.round

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM:  [[RND:%.*]] =  call half @llvm.round.f16(half [[A]])
// LLVM:  ret half [[RND]]
  return vrndah_f16(a);
}

// ALL-LABEL: test_vrndih_f16
float16_t test_vrndih_f16(float16_t a) {
// CIR: cir.nearbyint

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM:  [[RND:%.*]] =  call half @llvm.nearbyint.f16(half [[A]])
// LLVM:  ret half [[RND]]
  return vrndih_f16(a);
}

// ALL-LABEL: test_vrndmh_f16
float16_t test_vrndmh_f16(float16_t a) {
// CIR: cir.floor

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM:  [[RND:%.*]] =  call half @llvm.floor.f16(half [[A]])
// LLVM:  ret half [[RND]]
  return vrndmh_f16(a);
}

// ALL-LABEL: test_vrndnh_f16
float16_t test_vrndnh_f16(float16_t a) {
// CIR: cir.roundeven

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM:  [[RND:%.*]] =  call half @llvm.roundeven.f16(half [[A]])
// LLVM:  ret half [[RND]]
  return vrndnh_f16(a);
}

// ALL-LABEL: test_vrndph_f16
float16_t test_vrndph_f16(float16_t a) {
// CIR: cir.ceil

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM:  [[RND:%.*]] =  call half @llvm.ceil.f16(half [[A]])
// LLVM:  ret half [[RND]]
  return vrndph_f16(a);
}

// ALL-LABEL: test_vrndxh_f16
float16_t test_vrndxh_f16(float16_t a) {
// CIR: cir.rint

// LLVM-SAME: half {{.*}} [[A:%.*]])
// LLVM:  [[RND:%.*]] =  call half @llvm.rint.f16(half [[A]])
// LLVM:  ret half [[RND]]
  return vrndxh_f16(a);
}

//===------------------------------------------------------===//
// 2.5.1.4.  Square root
//===------------------------------------------------------===//
// ALL-LABEL: test_vsqrth_f16
float16_t test_vsqrth_f16(float16_t a) {
// CIR:  cir.sqrt

// LLVM-SAME: half{{.*}} [[A:%.*]])
// LLVM:  [[SQR:%.*]] = call half @llvm.sqrt.f16(half [[A]])
// LLVM:  ret half [[SQR]]
  return vsqrth_f16(a);
}

//===------------------------------------------------------===//
// 2.5.4.1. Negate
//===------------------------------------------------------===//
// ALL-LABEL: @test_vnegh_f16
float16_t test_vnegh_f16(float16_t a) {
// CIR: cir.fneg {{.*}} : !cir.f16

// LLVM-SAME: half{{.*}} [[A:%.*]])
// LLVM: [[NEG:%.*]] = fneg half [[A:%.*]]
// LLVM: ret half [[NEG]]
  return vnegh_f16(a);
}

//===------------------------------------------------------===//
// 2.5.1.9.3 Fused multiply-accumulate
//===------------------------------------------------------===//
// ALL-LABEL: test_vfmah_f16
float16_t test_vfmah_f16(float16_t a, float16_t b, float16_t c) {
// CIR: cir.fma {{.*}} : !cir.f16

// LLVM-SAME: half{{.*}} [[A:%.*]], half{{.*}} [[B:%.*]], half{{.*}} [[C:%.*]])
// LLVM:  [[FMA:%.*]] = call half @llvm.fma.f16(half [[B]], half [[C]], half [[A]])
// LLVM:  ret half [[FMA]]
  return vfmah_f16(a, b, c);
}

// ALL-LABEL: test_vfmsh_f16
float16_t test_vfmsh_f16(float16_t a, float16_t b, float16_t c) {
// CIR: [[SUB:%.*]] = cir.fneg %{{.*}} : !cir.f16
// CIR: cir.fma [[SUB]], {{.*}} : !cir.f16

// LLVM-SAME: half{{.*}} [[A:%.*]], half{{.*}} [[B:%.*]], half{{.*}} [[C:%.*]])
// LLVM:  [[SUB:%.*]] = fneg half [[B]]
// LLVM:  [[ADD:%.*]] = call half @llvm.fma.f16(half [[SUB]], half [[C]], half [[A]])
// LLVM:  ret half [[ADD]]
  return vfmsh_f16(a, b, c);
}

//===------------------------------------------------------===//
// 2.5.1.9.2  Multiply extended 
//===------------------------------------------------------===//
// ALL-LABEL: test_vmulxh_f16
float16_t test_vmulxh_f16(float16_t a, float16_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.fmulx"

// LLVM-SAME: half{{.*}} [[A:%.*]], half{{.*}} [[B:%.*]])
// LLVM:  [[MUL:%.*]] = call half @llvm.aarch64.neon.fmulx.f16(half [[A]], half [[B]])
// LLVM:  ret half [[MUL]]
  return vmulxh_f16(a, b);
}

//===------------------------------------------------------===//
// 2.5.4.2.  Absolute value
//===------------------------------------------------------===//
// ALL-LABEL: @test_vabs_f16(
float16x4_t test_vabs_f16(float16x4_t a) {
// CIR: {{%.*}} = cir.fabs {{%.*}} : !cir.vector<4 x !cir.f16>

// LLVM-SAME: <4 x half>{{.*}} [[A:%.*]])
// LLVM:  [[A_I16:%.*]] = bitcast <4 x half> [[A]] to <4 x i16>
// LLVM:  [[A_I8:%.*]] = bitcast <4 x i16> [[A_I16]] to <8 x i8>
// LLVM:  [[A_F16:%.*]] = bitcast <8 x i8> [[A_I8]] to <4 x half>
// LLVM:  [[ABS:%.*]] = call <4 x half> @llvm.fabs.v4f16(<4 x half> [[A_F16]])
// LLVM:  ret <4 x half> [[ABS]]
  return vabs_f16(a);
}

// ALL-LABEL: @test_vabsq_f16(
float16x8_t test_vabsq_f16(float16x8_t a) {
// CIR: {{%.*}} = cir.fabs {{%.*}} : !cir.vector<8 x !cir.f16>

// LLVM-SAME: <8 x half>{{.*}} [[A:%.*]])
// LLVM:  [[A_I16:%.*]] = bitcast <8 x half> [[A]] to <8 x i16>
// LLVM:  [[A_I8:%.*]] = bitcast <8 x i16> [[A_I16]] to <16 x i8>
// LLVM:  [[A_F16:%.*]] = bitcast <16 x i8> [[A_I8]] to <8 x half>
// LLVM:  [[ABS:%.*]] = call <8 x half> @llvm.fabs.v8f16(<8 x half> [[A_F16]])
// LLVM:  ret <8 x half> [[ABS]]
  return vabsq_f16(a);
}

//===------------------------------------------------------===//
// 2.1.1.12.1 Pairwise addition
// https://arm-software.github.io/acle/neon_intrinsics/advsimd.html#pairwise-addition
//===------------------------------------------------------===//
// LLVM-LABEL: @test_vpadd_f16(
// CIR-LABEL: @vpadd_f16(
float16x4_t test_vpadd_f16(float16x4_t a, float16x4_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.faddp" %{{.*}}, %{{.*}} : (!cir.vector<4 x !cir.f16>, !cir.vector<4 x !cir.f16>) -> !cir.vector<4 x !cir.f16>

// LLVM-SAME: <4 x half>{{.*}} [[A:%.*]], <4 x half>{{.*}} [[B:%.*]])
// LLVM: [[A_I16:%.*]] = bitcast <4 x half> [[A]] to <4 x i16>
// LLVM: [[B_I16:%.*]] = bitcast <4 x half> [[B]] to <4 x i16>
// LLVM: [[A_I8:%.*]] = bitcast <4 x i16> [[A_I16]] to <8 x i8>
// LLVM: [[B_I8:%.*]] = bitcast <4 x i16> [[B_I16]] to <8 x i8>
// LLVM: [[A_F16:%.*]] = bitcast <8 x i8> [[A_I8]] to <4 x half>
// LLVM: [[B_F16:%.*]] = bitcast <8 x i8> [[B_I8]] to <4 x half>
// LLVM: [[RES:%.*]] = call <4 x half> @llvm.aarch64.neon.faddp.v4f16(<4 x half> [[A_F16]], <4 x half> [[B_F16]])
// LLVM: [[RES_I8:%.*]] = bitcast <4 x half> [[RES]] to <8 x i8>
// LLVM: [[RES_I16:%.*]] = bitcast <8 x i8> [[RES_I8]] to <4 x i16>
// LLVM: [[RES_F16:%.*]] = bitcast <4 x i16> [[RES_I16]] to <4 x half>
// LLVM: ret <4 x half> [[RES_F16]]
  return vpadd_f16(a, b);
}

// LLVM-LABEL: @test_vpaddq_f16(
// CIR-LABEL: @vpaddq_f16(
float16x8_t test_vpaddq_f16(float16x8_t a, float16x8_t b) {
// CIR: cir.call_llvm_intrinsic "aarch64.neon.faddp" %{{.*}}, %{{.*}} : (!cir.vector<8 x !cir.f16>, !cir.vector<8 x !cir.f16>) -> !cir.vector<8 x !cir.f16>

// LLVM-SAME: <8 x half>{{.*}} [[A:%.*]], <8 x half>{{.*}} [[B:%.*]])
// LLVM: [[A_I16:%.*]] = bitcast <8 x half> [[A]] to <8 x i16>
// LLVM: [[B_I16:%.*]] = bitcast <8 x half> [[B]] to <8 x i16>
// LLVM: [[A_I8:%.*]] = bitcast <8 x i16> [[A_I16]] to <16 x i8>
// LLVM: [[B_I8:%.*]] = bitcast <8 x i16> [[B_I16]] to <16 x i8>
// LLVM: [[A_F16:%.*]] = bitcast <16 x i8> [[A_I8]] to <8 x half>
// LLVM: [[B_F16:%.*]] = bitcast <16 x i8> [[B_I8]] to <8 x half>
// LLVM: [[RES:%.*]] = call <8 x half> @llvm.aarch64.neon.faddp.v8f16(<8 x half> [[A_F16]], <8 x half> [[B_F16]])
// LLVM: [[RES_I8:%.*]] = bitcast <8 x half> [[RES]] to <16 x i8>
// LLVM: [[RES_I16:%.*]] = bitcast <16 x i8> [[RES_I8]] to <8 x i16>
// LLVM: [[RES_F16:%.*]] = bitcast <8 x i16> [[RES_I16]] to <8 x half>
// LLVM: ret <8 x half> [[RES_F16]]
  return vpaddq_f16(a, b);
}
