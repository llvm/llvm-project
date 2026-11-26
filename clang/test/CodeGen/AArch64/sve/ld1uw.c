// REQUIRES: aarch64-registered-target

// DEFINE: %{optimize} = opt -S -passes=mem2reg,instcombine,tailcallelim

// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve                        -fclangir -emit-cir -disable-O0-optnone -o - %s                       | FileCheck %s --check-prefixes=C,CIR %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -DSVE_OVERLOADED_FORMS -fclangir -emit-cir -disable-O0-optnone -o - %s                       | FileCheck %s --check-prefixes=C,CIR %}

// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve                        -fclangir -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -DSVE_OVERLOADED_FORMS -fclangir -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -DSVE_OVERLOADED_FORMS -fclangir -emit-llvm -disable-O0-optnone -o - -x c++ %s | %{optimize} | FileCheck %s --check-prefixes=CPP,LLVM %}

// RUN:                   %clang_cc1_cg_arm64_sve                                  -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM
// RUN:                   %clang_cc1_cg_arm64_sve -DSVE_OVERLOADED_FORMS           -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM
// RUN:                   %clang_cc1_cg_arm64_sve -DSVE_OVERLOADED_FORMS           -emit-llvm -disable-O0-optnone -o - -x c++ %s | %{optimize} | FileCheck %s --check-prefixes=CPP,LLVM

// RUN:                   %clang_cc1_cg_arm64_sme                        -S -disable-O0-optnone -Werror -Wall -o /dev/null %s

//=============================================================================
// NOTES
//
// Tests for SVE LD1UW intrinsics
//=============================================================================

#include <arm_sve.h>

#if defined __ARM_FEATURE_SME
#define MODE_ATTR __arm_streaming
#else
#define MODE_ATTR
#endif

#ifdef SVE_OVERLOADED_FORMS
// A simple used,unused... macro, long enough to represent any SVE builtin.
#define SVE_ACLE_FUNC(A1,A2_UNUSED,A3,A4_UNUSED) A1##A3
#else
#define SVE_ACLE_FUNC(A1,A2,A3,A4) A1##A2##A3##A4
#endif

// C-LABEL: @test_svld1uw_s64(
// CPP-LABEL: @_Z16test_svld1uw_s64u10__SVBool_tPKj(
svint64_t test_svld1uw_s64(svbool_t pg, const uint32_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u32i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i32> @llvm.masked.load.nxv2i32.p0(ptr align 1 [[BASE:%.*]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i32> zeroinitializer)
// LLVM:    [[TMP2:%.*]] = zext <vscale x 2 x i32> [[TMP1]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP2]]
  return svld1uw_s64(pg, base);
}

// C-LABEL: @test_svld1uw_u64(
// CPP-LABEL: @_Z16test_svld1uw_u64u10__SVBool_tPKj(
svuint64_t test_svld1uw_u64(svbool_t pg, const uint32_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u32i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i32> @llvm.masked.load.nxv2i32.p0(ptr align 1 [[BASE:%.*]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i32> zeroinitializer)
// LLVM:    [[TMP2:%.*]] = zext <vscale x 2 x i32> [[TMP1]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP2]]
  return svld1uw_u64(pg, base);
}

// C-LABEL: @test_svld1uw_vnum_s64(
// CPP-LABEL: @_Z21test_svld1uw_vnum_s64u10__SVBool_tPKjl(
svint64_t test_svld1uw_vnum_s64(svbool_t pg, const uint32_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[2] x !u32i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u32i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [8 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 2 x i32> @llvm.masked.load.nxv2i32.p0(ptr align 1 [[TMP3]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i32> zeroinitializer)
// LLVM:    [[TMP5:%.*]] = zext <vscale x 2 x i32> [[TMP4]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP5]]
  return svld1uw_vnum_s64(pg, base, vnum);
}

// C-LABEL: @test_svld1uw_vnum_u64(
// CPP-LABEL: @_Z21test_svld1uw_vnum_u64u10__SVBool_tPKjl(
svuint64_t test_svld1uw_vnum_u64(svbool_t pg, const uint32_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[2] x !u32i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u32i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [8 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 2 x i32> @llvm.masked.load.nxv2i32.p0(ptr align 1 [[TMP3]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i32> zeroinitializer)
// LLVM:    [[TMP5:%.*]] = zext <vscale x 2 x i32> [[TMP4]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP5]]
  return svld1uw_vnum_u64(pg, base, vnum);
}
