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
// Tests for SVE LD1UH intrinsics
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

// C-LABEL: @test_svld1uh_s32(
// CPP-LABEL: @_Z16test_svld1uh_s32u10__SVBool_tPKt(
svint32_t test_svld1uh_s32(svbool_t pg, const uint16_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !u16i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[4] x !s32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x i16> @llvm.masked.load.nxv4i16.p0(ptr align 1 [[BASE:%.*]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x i16> zeroinitializer)
// LLVM:    [[TMP2:%.*]] = zext <vscale x 4 x i16> [[TMP1]] to <vscale x 4 x i32>
// LLVM:    ret <vscale x 4 x i32> [[TMP2]]
  return svld1uh_s32(pg, base);
}

// C-LABEL: @test_svld1uh_s64(
// CPP-LABEL: @_Z16test_svld1uh_s64u10__SVBool_tPKt(
svint64_t test_svld1uh_s64(svbool_t pg, const uint16_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u16i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i16> @llvm.masked.load.nxv2i16.p0(ptr align 1 [[BASE:%.*]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i16> zeroinitializer)
// LLVM:    [[TMP2:%.*]] = zext <vscale x 2 x i16> [[TMP1]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP2]]
  return svld1uh_s64(pg, base);
}

// C-LABEL: @test_svld1uh_u32(
// CPP-LABEL: @_Z16test_svld1uh_u32u10__SVBool_tPKt(
svuint32_t test_svld1uh_u32(svbool_t pg, const uint16_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !u16i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[4] x !u32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x i16> @llvm.masked.load.nxv4i16.p0(ptr align 1 [[BASE:%.*]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x i16> zeroinitializer)
// LLVM:    [[TMP2:%.*]] = zext <vscale x 4 x i16> [[TMP1]] to <vscale x 4 x i32>
// LLVM:    ret <vscale x 4 x i32> [[TMP2]]
  return svld1uh_u32(pg, base);
}

// C-LABEL: @test_svld1uh_u64(
// CPP-LABEL: @_Z16test_svld1uh_u64u10__SVBool_tPKt(
svuint64_t test_svld1uh_u64(svbool_t pg, const uint16_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u16i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i16> @llvm.masked.load.nxv2i16.p0(ptr align 1 [[BASE:%.*]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i16> zeroinitializer)
// LLVM:    [[TMP2:%.*]] = zext <vscale x 2 x i16> [[TMP1]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP2]]
  return svld1uh_u64(pg, base);
}

// C-LABEL: @test_svld1uh_vnum_s32(
// CPP-LABEL: @_Z21test_svld1uh_vnum_s32u10__SVBool_tPKtl(
svint32_t test_svld1uh_vnum_s32(svbool_t pg, const uint16_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[4] x !u16i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !u16i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[4] x !s32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [8 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 4 x i16> @llvm.masked.load.nxv4i16.p0(ptr align 1 [[TMP3]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x i16> zeroinitializer)
// LLVM:    [[TMP5:%.*]] = zext <vscale x 4 x i16> [[TMP4]] to <vscale x 4 x i32>
// LLVM:    ret <vscale x 4 x i32> [[TMP5]]
  return svld1uh_vnum_s32(pg, base, vnum);
}

// C-LABEL: @test_svld1uh_vnum_s64(
// CPP-LABEL: @_Z21test_svld1uh_vnum_s64u10__SVBool_tPKtl(
svint64_t test_svld1uh_vnum_s64(svbool_t pg, const uint16_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[2] x !u16i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u16i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [4 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 2 x i16> @llvm.masked.load.nxv2i16.p0(ptr align 1 [[TMP3]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i16> zeroinitializer)
// LLVM:    [[TMP5:%.*]] = zext <vscale x 2 x i16> [[TMP4]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP5]]
  return svld1uh_vnum_s64(pg, base, vnum);
}

// C-LABEL: @test_svld1uh_vnum_u32(
// CPP-LABEL: @_Z21test_svld1uh_vnum_u32u10__SVBool_tPKtl(
svuint32_t test_svld1uh_vnum_u32(svbool_t pg, const uint16_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[4] x !u16i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !u16i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[4] x !u32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [8 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 4 x i16> @llvm.masked.load.nxv4i16.p0(ptr align 1 [[TMP3]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x i16> zeroinitializer)
// LLVM:    [[TMP5:%.*]] = zext <vscale x 4 x i16> [[TMP4]] to <vscale x 4 x i32>
// LLVM:    ret <vscale x 4 x i32> [[TMP5]]
  return svld1uh_vnum_u32(pg, base, vnum);
}

// C-LABEL: @test_svld1uh_vnum_u64(
// CPP-LABEL: @_Z21test_svld1uh_vnum_u64u10__SVBool_tPKtl(
svuint64_t test_svld1uh_vnum_u64(svbool_t pg, const uint16_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[2] x !u16i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u16i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [4 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 2 x i16> @llvm.masked.load.nxv2i16.p0(ptr align 1 [[TMP3]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i16> zeroinitializer)
// LLVM:    [[TMP5:%.*]] = zext <vscale x 2 x i16> [[TMP4]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP5]]
  return svld1uh_vnum_u64(pg, base, vnum);
}
