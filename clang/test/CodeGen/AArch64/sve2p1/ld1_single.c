// REQUIRES: aarch64-registered-target

// DEFINE: %{optimize} = opt -S -passes=mem2reg,instcombine,tailcallelim

// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +sve2 -target-feature +sve2p1                        -fclangir -emit-cir -disable-O0-optnone -o - %s                       | FileCheck %s --check-prefixes=C,CIR %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +sve2 -target-feature +sve2p1 -DSVE_OVERLOADED_FORMS -fclangir -emit-cir -disable-O0-optnone -o - %s                       | FileCheck %s --check-prefixes=C,CIR %}

// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +sve2 -target-feature +sve2p1                        -fclangir -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +sve2 -target-feature +sve2p1 -DSVE_OVERLOADED_FORMS -fclangir -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -target-feature +sve2 -target-feature +sve2p1 -DSVE_OVERLOADED_FORMS -fclangir -emit-llvm -disable-O0-optnone -o - -x c++ %s | %{optimize} | FileCheck %s --check-prefixes=CPP,LLVM %}

// RUN:                   %clang_cc1_cg_arm64_sve -target-feature +sve2 -target-feature +sve2p1                                  -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM
// RUN:                   %clang_cc1_cg_arm64_sve -target-feature +sve2 -target-feature +sve2p1 -DSVE_OVERLOADED_FORMS           -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM
// RUN:                   %clang_cc1_cg_arm64_sve -target-feature +sve2 -target-feature +sve2p1 -DSVE_OVERLOADED_FORMS           -emit-llvm -disable-O0-optnone -o - -x c++ %s | %{optimize} | FileCheck %s --check-prefixes=CPP,LLVM

// RUN:                   %clang_cc1_cg_arm64_sve -target-feature +sve2 -target-feature +sve2p1                        -S -disable-O0-optnone -Werror -Wall -o /dev/null %s

//=============================================================================
// NOTES
//
// Tests for SVE2.1 LD1UWQ and LD1UDQ intrinsics
//=============================================================================

#include <arm_sve.h>

#ifdef SVE_OVERLOADED_FORMS
// A simple used,unused... macro, long enough to represent any SVE builtin.
#define SVE_ACLE_FUNC(A1,A2_UNUSED,A3,A4_UNUSED) A1##A3
#else
#define SVE_ACLE_FUNC(A1,A2,A3,A4) A1##A2##A3##A4
#endif

// C-LABEL: @test_svld1uwq_u32(
// CPP-LABEL: @_Z17test_svld1uwq_u32u10__SVBool_tPKj(
svuint32_t test_svld1uwq_u32(svbool_t pred, uint32_t const * base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1uwq"
// CIR-SAME: -> !cir.vector<[4] x !u32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x i32> @llvm.aarch64.sve.ld1uwq.nxv4i32.p0(<vscale x 1 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 4 x i32> [[TMP1]]
  return SVE_ACLE_FUNC(svld1uwq, _u32, , )(pred, base);
}

// C-LABEL: @test_svld1uwq_vnum_u32(
// CPP-LABEL: @_Z22test_svld1uwq_vnum_u32u10__SVBool_tPKj(
svuint32_t test_svld1uwq_vnum_u32(svbool_t pred, uint32_t const * base) {
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[1] x !u32i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1uwq"
// CIR-SAME: -> !cir.vector<[4] x !u32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[DOTIDX:%.*]] = mul{{( nsw)?}} i64 [[TMP1]], -32
// LLVM:    [[TMP2:%.*]] = getelementptr i8, ptr [[BASE:%.*]], i64 [[DOTIDX]]
// LLVM:    [[TMP3:%.*]] = tail call <vscale x 4 x i32> @llvm.aarch64.sve.ld1uwq.nxv4i32.p0(<vscale x 1 x i1> [[TMP0]], ptr [[TMP2]])
// LLVM:    ret <vscale x 4 x i32> [[TMP3]]
  return SVE_ACLE_FUNC(svld1uwq_vnum, _u32, , )(pred, base, -8);
}

// C-LABEL: @test_svld1uwq_s32(
// CPP-LABEL: @_Z17test_svld1uwq_s32u10__SVBool_tPKi(
svint32_t test_svld1uwq_s32(svbool_t pred, int32_t const * base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1uwq"
// CIR-SAME: -> !cir.vector<[4] x !s32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x i32> @llvm.aarch64.sve.ld1uwq.nxv4i32.p0(<vscale x 1 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 4 x i32> [[TMP1]]
  return SVE_ACLE_FUNC(svld1uwq, _s32, , )(pred, base);
}

// C-LABEL: @test_svld1uwq_vnum_s32(
// CPP-LABEL: @_Z22test_svld1uwq_vnum_s32u10__SVBool_tPKi(
svint32_t test_svld1uwq_vnum_s32(svbool_t pred, int32_t const * base) {
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[1] x !s32i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1uwq"
// CIR-SAME: -> !cir.vector<[4] x !s32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[DOTIDX:%.*]] = mul{{( nuw nsw)?}} i64 [[TMP1]], 28
// LLVM:    [[TMP2:%.*]] = getelementptr i8, ptr [[BASE:%.*]], i64 [[DOTIDX]]
// LLVM:    [[TMP3:%.*]] = tail call <vscale x 4 x i32> @llvm.aarch64.sve.ld1uwq.nxv4i32.p0(<vscale x 1 x i1> [[TMP0]], ptr [[TMP2]])
// LLVM:    ret <vscale x 4 x i32> [[TMP3]]
  return SVE_ACLE_FUNC(svld1uwq_vnum, _s32, , )(pred, base, 7);
}

// C-LABEL: @test_svld1uwq_f32(
// CPP-LABEL: @_Z17test_svld1uwq_f32u10__SVBool_tPKf(
svfloat32_t test_svld1uwq_f32(svbool_t pred, float32_t const * base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1uwq"
// CIR-SAME: -> !cir.vector<[4] x !cir.float, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x float> @llvm.aarch64.sve.ld1uwq.nxv4f32.p0(<vscale x 1 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 4 x float> [[TMP1]]
  return SVE_ACLE_FUNC(svld1uwq, _f32, , )(pred, base);
}

// C-LABEL: @test_svld1uwq_vnum_f32(
// CPP-LABEL: @_Z22test_svld1uwq_vnum_f32u10__SVBool_tPKf(
svfloat32_t test_svld1uwq_vnum_f32(svbool_t pred, float32_t const * base) {
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[1] x !cir.float, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1uwq"
// CIR-SAME: -> !cir.vector<[4] x !cir.float, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[DOTIDX:%.*]] = mul{{( nsw)?}} i64 [[TMP1]], -32
// LLVM:    [[TMP2:%.*]] = getelementptr i8, ptr [[BASE:%.*]], i64 [[DOTIDX]]
// LLVM:    [[TMP3:%.*]] = tail call <vscale x 4 x float> @llvm.aarch64.sve.ld1uwq.nxv4f32.p0(<vscale x 1 x i1> [[TMP0]], ptr [[TMP2]])
// LLVM:    ret <vscale x 4 x float> [[TMP3]]
  return SVE_ACLE_FUNC(svld1uwq_vnum, _f32, , )(pred, base, -8);
}

// C-LABEL: @test_svld1udq_u64(
// CPP-LABEL: @_Z17test_svld1udq_u64u10__SVBool_tPKm(
svuint64_t test_svld1udq_u64(svbool_t pred, uint64_t const * base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1udq"
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i64> @llvm.aarch64.sve.ld1udq.nxv2i64.p0(<vscale x 1 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 2 x i64> [[TMP1]]
  return SVE_ACLE_FUNC(svld1udq, _u64, , )(pred, base);
}

// C-LABEL: @test_svld1udq_vnum_u64(
// CPP-LABEL: @_Z22test_svld1udq_vnum_u64u10__SVBool_tPKm(
svuint64_t test_svld1udq_vnum_u64(svbool_t pred, uint64_t const * base) {
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[1] x !u64i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1udq"
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[DOTIDX:%.*]] = mul{{( nuw nsw)?}} i64 [[TMP1]], 56
// LLVM:    [[TMP2:%.*]] = getelementptr i8, ptr [[BASE:%.*]], i64 [[DOTIDX]]
// LLVM:    [[TMP3:%.*]] = tail call <vscale x 2 x i64> @llvm.aarch64.sve.ld1udq.nxv2i64.p0(<vscale x 1 x i1> [[TMP0]], ptr [[TMP2]])
// LLVM:    ret <vscale x 2 x i64> [[TMP3]]
  return SVE_ACLE_FUNC(svld1udq_vnum, _u64, , )(pred, base, 7);
}

// C-LABEL: @test_svld1udq_s64(
// CPP-LABEL: @_Z17test_svld1udq_s64u10__SVBool_tPKl(
svint64_t test_svld1udq_s64(svbool_t pred, int64_t const * base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1udq"
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i64> @llvm.aarch64.sve.ld1udq.nxv2i64.p0(<vscale x 1 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 2 x i64> [[TMP1]]
  return SVE_ACLE_FUNC(svld1udq, _s64, , )(pred, base);
}

// C-LABEL: @test_svld1udq_vnum_s64(
// CPP-LABEL: @_Z22test_svld1udq_vnum_s64u10__SVBool_tPKl(
svint64_t test_svld1udq_vnum_s64(svbool_t pred, int64_t const * base) {
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[1] x !s64i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1udq"
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[DOTIDX:%.*]] = mul{{( nsw)?}} i64 [[TMP1]], -64
// LLVM:    [[TMP2:%.*]] = getelementptr i8, ptr [[BASE:%.*]], i64 [[DOTIDX]]
// LLVM:    [[TMP3:%.*]] = tail call <vscale x 2 x i64> @llvm.aarch64.sve.ld1udq.nxv2i64.p0(<vscale x 1 x i1> [[TMP0]], ptr [[TMP2]])
// LLVM:    ret <vscale x 2 x i64> [[TMP3]]
  return SVE_ACLE_FUNC(svld1udq_vnum, _s64, , )(pred, base, -8);
}

// C-LABEL: @test_svld1udq_f64(
// CPP-LABEL: @_Z17test_svld1udq_f64u10__SVBool_tPKd(
svfloat64_t test_svld1udq_f64(svbool_t pred, float64_t const * base) {
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1udq"
// CIR-SAME: -> !cir.vector<[2] x !cir.double, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x double> @llvm.aarch64.sve.ld1udq.nxv2f64.p0(<vscale x 1 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    ret <vscale x 2 x double> [[TMP1]]
  return SVE_ACLE_FUNC(svld1udq, _f64, , )(pred, base);
}

// C-LABEL: @test_svld1udq_vnum_f64(
// CPP-LABEL: @_Z22test_svld1udq_vnum_f64u10__SVBool_tPKd(
svfloat64_t test_svld1udq_vnum_f64(svbool_t pred, float64_t const * base) {
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[1] x !cir.double, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1udq"
// CIR-SAME: -> !cir.vector<[2] x !cir.double, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 1 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv1i1(<vscale x 16 x i1> [[PRED:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[DOTIDX:%.*]] = mul{{( nuw nsw)?}} i64 [[TMP1]], 56
// LLVM:    [[TMP2:%.*]] = getelementptr i8, ptr [[BASE:%.*]], i64 [[DOTIDX]]
// LLVM:    [[TMP3:%.*]] = tail call <vscale x 2 x double> @llvm.aarch64.sve.ld1udq.nxv2f64.p0(<vscale x 1 x i1> [[TMP0]], ptr [[TMP2]])
// LLVM:    ret <vscale x 2 x double> [[TMP3]]
  return SVE_ACLE_FUNC(svld1udq_vnum, _f64, , )(pred, base, 7);
}
