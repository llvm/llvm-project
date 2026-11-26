// REQUIRES: aarch64-registered-target

// DEFINE: %{optimize} = opt -S -passes=mem2reg,tailcallelim

// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +f64mm                        -fclangir -emit-cir -disable-O0-optnone -o - %s                       | FileCheck %s --check-prefixes=C,CIR %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +f64mm -DSVE_OVERLOADED_FORMS -fclangir -emit-cir -disable-O0-optnone -o - %s                       | FileCheck %s --check-prefixes=C,CIR %}

// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +f64mm                        -fclangir -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +f64mm -DSVE_OVERLOADED_FORMS -fclangir -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +f64mm -DSVE_OVERLOADED_FORMS -fclangir -emit-llvm -disable-O0-optnone -o - -x c++ %s | %{optimize} | FileCheck %s --check-prefixes=CPP,LLVM %}

// RUN:                   %clang_cc1_cg_arm64_sve -target-feature +f64mm                                  -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM
// RUN:                   %clang_cc1_cg_arm64_sve -target-feature +f64mm -DSVE_OVERLOADED_FORMS           -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM
// RUN:                   %clang_cc1_cg_arm64_sve -target-feature +f64mm -DSVE_OVERLOADED_FORMS           -emit-llvm -disable-O0-optnone -o - -x c++ %s | %{optimize} | FileCheck %s --check-prefixes=CPP,LLVM

// RUN:                   %clang_cc1_cg_arm64_sve -target-feature +f64mm                        -S -disable-O0-optnone -Werror -Wall -o /dev/null %s

//=============================================================================
// NOTES
//
// Tests for SVE LD1RO intrinsics
//=============================================================================

#include <arm_sve.h>

#ifdef SVE_OVERLOADED_FORMS
// A simple used,unused... macro, long enough to represent any SVE builtin.
#define SVE_ACLE_FUNC(A1,A2_UNUSED,A3,A4_UNUSED) A1##A3
#else
#define SVE_ACLE_FUNC(A1,A2,A3,A4) A1##A2##A3##A4
#endif

// C-LABEL: @test_svld1ro_mf8(
// CPP-LABEL: @_Z16test_svld1ro_mf8u10__SVBool_tPKu6__mfp8(
svmfloat8_t test_svld1ro_mf8(svbool_t pg, mfloat8_t const *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[16] x !cir.mfp8, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 16 x i8> @llvm.aarch64.sve.ld1ro.nxv16i8.p0(<vscale x 16 x i1> [[PG:%.*]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 16 x i8> [[TMP0]]
  return SVE_ACLE_FUNC(svld1ro, _mf8, , )(pg, base);
}

// C-LABEL: @test_svld1ro_s8(
// CPP-LABEL: @_Z15test_svld1ro_s8u10__SVBool_tPKa(
svint8_t test_svld1ro_s8(svbool_t pg, const int8_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[16] x !s8i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 16 x i8> @llvm.aarch64.sve.ld1ro.nxv16i8.p0(<vscale x 16 x i1> [[PG:%.*]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 16 x i8> [[TMP0]]
  return SVE_ACLE_FUNC(svld1ro, _s8, , )(pg, base);
}

// C-LABEL: @test_svld1ro_s16(
// CPP-LABEL: @_Z16test_svld1ro_s16u10__SVBool_tPKs(
svint16_t test_svld1ro_s16(svbool_t pg, const int16_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[8] x !s16i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 8 x i16> @llvm.aarch64.sve.ld1ro.nxv8i16.p0(<vscale x 8 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 8 x i16> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _s16, , )(pg, base);
}

// C-LABEL: @test_svld1ro_s32(
// CPP-LABEL: @_Z16test_svld1ro_s32u10__SVBool_tPKi(
svint32_t test_svld1ro_s32(svbool_t pg, const int32_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[4] x !s32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x i32> @llvm.aarch64.sve.ld1ro.nxv4i32.p0(<vscale x 4 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 4 x i32> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _s32, , )(pg, base);
}

// C-LABEL: @test_svld1ro_s64(
// CPP-LABEL: @_Z16test_svld1ro_s64u10__SVBool_tPKl(
svint64_t test_svld1ro_s64(svbool_t pg, const int64_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i64> @llvm.aarch64.sve.ld1ro.nxv2i64.p0(<vscale x 2 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 2 x i64> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _s64, , )(pg, base);
}

// C-LABEL: @test_svld1ro_u8(
// CPP-LABEL: @_Z15test_svld1ro_u8u10__SVBool_tPKh(
svuint8_t test_svld1ro_u8(svbool_t pg, const uint8_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[16] x !u8i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 16 x i8> @llvm.aarch64.sve.ld1ro.nxv16i8.p0(<vscale x 16 x i1> [[PG:%.*]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 16 x i8> [[TMP0]]
  return SVE_ACLE_FUNC(svld1ro, _u8, , )(pg, base);
}

// C-LABEL: @test_svld1ro_u16(
// CPP-LABEL: @_Z16test_svld1ro_u16u10__SVBool_tPKt(
svuint16_t test_svld1ro_u16(svbool_t pg, const uint16_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[8] x !u16i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 8 x i16> @llvm.aarch64.sve.ld1ro.nxv8i16.p0(<vscale x 8 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 8 x i16> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _u16, , )(pg, base);
}

// C-LABEL: @test_svld1ro_u32(
// CPP-LABEL: @_Z16test_svld1ro_u32u10__SVBool_tPKj(
svuint32_t test_svld1ro_u32(svbool_t pg, const uint32_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[4] x !u32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x i32> @llvm.aarch64.sve.ld1ro.nxv4i32.p0(<vscale x 4 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 4 x i32> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _u32, , )(pg, base);
}

// C-LABEL: @test_svld1ro_u64(
// CPP-LABEL: @_Z16test_svld1ro_u64u10__SVBool_tPKm(
svuint64_t test_svld1ro_u64(svbool_t pg, const uint64_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i64> @llvm.aarch64.sve.ld1ro.nxv2i64.p0(<vscale x 2 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 2 x i64> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _u64, , )(pg, base);
}

// C-LABEL: @test_svld1ro_f16(
// CPP-LABEL: @_Z16test_svld1ro_f16u10__SVBool_tPKDh(
svfloat16_t test_svld1ro_f16(svbool_t pg, const float16_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[8] x !cir.f16, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 8 x half> @llvm.aarch64.sve.ld1ro.nxv8f16.p0(<vscale x 8 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 8 x half> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _f16, , )(pg, base);
}

// C-LABEL: @test_svld1ro_f32(
// CPP-LABEL: @_Z16test_svld1ro_f32u10__SVBool_tPKf(
svfloat32_t test_svld1ro_f32(svbool_t pg, const float32_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[4] x !cir.float, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x float> @llvm.aarch64.sve.ld1ro.nxv4f32.p0(<vscale x 4 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 4 x float> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _f32, , )(pg, base);
}

// C-LABEL: @test_svld1ro_f64(
// CPP-LABEL: @_Z16test_svld1ro_f64u10__SVBool_tPKd(
svfloat64_t test_svld1ro_f64(svbool_t pg, const float64_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[2] x !cir.double, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x double> @llvm.aarch64.sve.ld1ro.nxv2f64.p0(<vscale x 2 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 2 x double> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _f64, , )(pg, base);
}

// C-LABEL: @test_svld1ro_bf16(
// CPP-LABEL: @_Z17test_svld1ro_bf16u10__SVBool_tPKu6__bf16(
svbfloat16_t test_svld1ro_bf16(svbool_t pg, const bfloat16_t *base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1ro"
// CIR-SAME: -> !cir.vector<[8] x !cir.bf16, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 8 x bfloat> @llvm.aarch64.sve.ld1ro.nxv8bf16.p0(<vscale x 8 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 8 x bfloat> [[TMP1]]
  return SVE_ACLE_FUNC(svld1ro, _bf16, , )(pg, base);
}
