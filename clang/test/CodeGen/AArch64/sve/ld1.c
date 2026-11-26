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
// Tests for SVE LD1 intrinsics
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

// C-LABEL: @test_svld1_s8(
// CPP-LABEL: @_Z13test_svld1_s8u10__SVBool_tPKa(
svint8_t test_svld1_s8(svbool_t pg, const int8_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[16] x !s8i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 16 x i8> @llvm.masked.load.nxv16i8.p0(ptr align 1 [[BASE:%.*]], <vscale x 16 x i1> [[PG:%.*]], <vscale x 16 x i8> zeroinitializer)
// LLVM:    ret <vscale x 16 x i8> [[TMP0]]
  return SVE_ACLE_FUNC(svld1,_s8,,)(pg, base);
}

// C-LABEL: @test_svld1_s16(
// CPP-LABEL: @_Z14test_svld1_s16u10__SVBool_tPKs(
svint16_t test_svld1_s16(svbool_t pg, const int16_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[8] x !s16i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 8 x i16> @llvm.masked.load.nxv8i16.p0(ptr align 1 [[BASE:%.*]], <vscale x 8 x i1> [[TMP0]], <vscale x 8 x i16> zeroinitializer)
// LLVM:    ret <vscale x 8 x i16> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_s16,,)(pg, base);
}

// C-LABEL: @test_svld1_s32(
// CPP-LABEL: @_Z14test_svld1_s32u10__SVBool_tPKi(
svint32_t test_svld1_s32(svbool_t pg, const int32_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !s32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x i32> @llvm.masked.load.nxv4i32.p0(ptr align 1 [[BASE:%.*]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x i32> zeroinitializer)
// LLVM:    ret <vscale x 4 x i32> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_s32,,)(pg, base);
}

// C-LABEL: @test_svld1_s64(
// CPP-LABEL: @_Z14test_svld1_s64u10__SVBool_tPKl(
svint64_t test_svld1_s64(svbool_t pg, const int64_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i64> @llvm.masked.load.nxv2i64.p0(ptr align 1 [[BASE:%.*]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i64> zeroinitializer)
// LLVM:    ret <vscale x 2 x i64> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_s64,,)(pg, base);
}

// C-LABEL: @test_svld1_u8(
// CPP-LABEL: @_Z13test_svld1_u8u10__SVBool_tPKh(
svuint8_t test_svld1_u8(svbool_t pg, const uint8_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[16] x !u8i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 16 x i8> @llvm.masked.load.nxv16i8.p0(ptr align 1 [[BASE:%.*]], <vscale x 16 x i1> [[PG:%.*]], <vscale x 16 x i8> zeroinitializer)
// LLVM:    ret <vscale x 16 x i8> [[TMP0]]
  return SVE_ACLE_FUNC(svld1,_u8,,)(pg, base);
}

// C-LABEL: @test_svld1_u16(
// CPP-LABEL: @_Z14test_svld1_u16u10__SVBool_tPKt(
svuint16_t test_svld1_u16(svbool_t pg, const uint16_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[8] x !u16i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 8 x i16> @llvm.masked.load.nxv8i16.p0(ptr align 1 [[BASE:%.*]], <vscale x 8 x i1> [[TMP0]], <vscale x 8 x i16> zeroinitializer)
// LLVM:    ret <vscale x 8 x i16> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_u16,,)(pg, base);
}

// C-LABEL: @test_svld1_u32(
// CPP-LABEL: @_Z14test_svld1_u32u10__SVBool_tPKj(
svuint32_t test_svld1_u32(svbool_t pg, const uint32_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !u32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x i32> @llvm.masked.load.nxv4i32.p0(ptr align 1 [[BASE:%.*]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x i32> zeroinitializer)
// LLVM:    ret <vscale x 4 x i32> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_u32,,)(pg, base);
}

// C-LABEL: @test_svld1_u64(
// CPP-LABEL: @_Z14test_svld1_u64u10__SVBool_tPKm(
svuint64_t test_svld1_u64(svbool_t pg, const uint64_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i64> @llvm.masked.load.nxv2i64.p0(ptr align 1 [[BASE:%.*]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i64> zeroinitializer)
// LLVM:    ret <vscale x 2 x i64> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_u64,,)(pg, base);
}

// C-LABEL: @test_svld1_f16(
// CPP-LABEL: @_Z14test_svld1_f16u10__SVBool_tPKDh(
svfloat16_t test_svld1_f16(svbool_t pg, const float16_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[8] x !cir.f16, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 8 x half> @llvm.masked.load.nxv8f16.p0(ptr align 1 [[BASE:%.*]], <vscale x 8 x i1> [[TMP0]], <vscale x 8 x half> zeroinitializer)
// LLVM:    ret <vscale x 8 x half> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_f16,,)(pg, base);
}

// C-LABEL: @test_svld1_f32(
// CPP-LABEL: @_Z14test_svld1_f32u10__SVBool_tPKf(
svfloat32_t test_svld1_f32(svbool_t pg, const float32_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !cir.float, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 4 x float> @llvm.masked.load.nxv4f32.p0(ptr align 1 [[BASE:%.*]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x float> zeroinitializer)
// LLVM:    ret <vscale x 4 x float> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_f32,,)(pg, base);
}

// C-LABEL: @test_svld1_f64(
// CPP-LABEL: @_Z14test_svld1_f64u10__SVBool_tPKd(
svfloat64_t test_svld1_f64(svbool_t pg, const float64_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !cir.double, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x double> @llvm.masked.load.nxv2f64.p0(ptr align 1 [[BASE:%.*]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x double> zeroinitializer)
// LLVM:    ret <vscale x 2 x double> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_f64,,)(pg, base);
}

// C-LABEL: @test_svld1_mf8(
// CPP-LABEL: @_Z14test_svld1_mf8u10__SVBool_tPKu6__mfp8(
svmfloat8_t test_svld1_mf8(svbool_t pg, const mfloat8_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[16] x !cir.mfp8, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 16 x i8> @llvm.masked.load.nxv16i8.p0(ptr align 1 [[BASE:%.*]], <vscale x 16 x i1> [[PG:%.*]], <vscale x 16 x i8> zeroinitializer)
// LLVM:    ret <vscale x 16 x i8> [[TMP0]]
  return SVE_ACLE_FUNC(svld1,_mf8,,)(pg, base);
}

// C-LABEL: @test_svld1_vnum_s8(
// CPP-LABEL: @_Z18test_svld1_vnum_s8u10__SVBool_tPKal(
svint8_t test_svld1_vnum_s8(svbool_t pg, const int8_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[16] x !s8i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[16] x !s8i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP1:%.*]] = mul i64 [[TMP0]], [[VNUM:%.*]]
// LLVM:    [[TMP2:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP1]]
// LLVM:    [[TMP3:%.*]] = tail call <vscale x 16 x i8> @llvm.masked.load.nxv16i8.p0(ptr align 1 [[TMP2]], <vscale x 16 x i1> [[PG:%.*]], <vscale x 16 x i8> zeroinitializer)
// LLVM:    ret <vscale x 16 x i8> [[TMP3]]
  return SVE_ACLE_FUNC(svld1_vnum,_s8,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_s16(
// CPP-LABEL: @_Z19test_svld1_vnum_s16u10__SVBool_tPKsl(
svint16_t test_svld1_vnum_s16(svbool_t pg, const int16_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[8] x !s16i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[8] x !s16i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 8 x i16> @llvm.masked.load.nxv8i16.p0(ptr align 1 [[TMP3]], <vscale x 8 x i1> [[TMP0]], <vscale x 8 x i16> zeroinitializer)
// LLVM:    ret <vscale x 8 x i16> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_s16,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_s32(
// CPP-LABEL: @_Z19test_svld1_vnum_s32u10__SVBool_tPKil(
svint32_t test_svld1_vnum_s32(svbool_t pg, const int32_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[4] x !s32i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !s32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 4 x i32> @llvm.masked.load.nxv4i32.p0(ptr align 1 [[TMP3]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x i32> zeroinitializer)
// LLVM:    ret <vscale x 4 x i32> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_s32,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_s64(
// CPP-LABEL: @_Z19test_svld1_vnum_s64u10__SVBool_tPKll(
svint64_t test_svld1_vnum_s64(svbool_t pg, const int64_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[2] x !s64i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 2 x i64> @llvm.masked.load.nxv2i64.p0(ptr align 1 [[TMP3]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i64> zeroinitializer)
// LLVM:    ret <vscale x 2 x i64> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_s64,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_u8(
// CPP-LABEL: @_Z18test_svld1_vnum_u8u10__SVBool_tPKhl(
svuint8_t test_svld1_vnum_u8(svbool_t pg, const uint8_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[16] x !u8i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[16] x !u8i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP1:%.*]] = mul i64 [[TMP0]], [[VNUM:%.*]]
// LLVM:    [[TMP2:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP1]]
// LLVM:    [[TMP3:%.*]] = tail call <vscale x 16 x i8> @llvm.masked.load.nxv16i8.p0(ptr align 1 [[TMP2]], <vscale x 16 x i1> [[PG:%.*]], <vscale x 16 x i8> zeroinitializer)
// LLVM:    ret <vscale x 16 x i8> [[TMP3]]
  return SVE_ACLE_FUNC(svld1_vnum,_u8,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_u16(
// CPP-LABEL: @_Z19test_svld1_vnum_u16u10__SVBool_tPKtl(
svuint16_t test_svld1_vnum_u16(svbool_t pg, const uint16_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[8] x !u16i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[8] x !u16i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 8 x i16> @llvm.masked.load.nxv8i16.p0(ptr align 1 [[TMP3]], <vscale x 8 x i1> [[TMP0]], <vscale x 8 x i16> zeroinitializer)
// LLVM:    ret <vscale x 8 x i16> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_u16,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_u32(
// CPP-LABEL: @_Z19test_svld1_vnum_u32u10__SVBool_tPKjl(
svuint32_t test_svld1_vnum_u32(svbool_t pg, const uint32_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[4] x !u32i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !u32i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 4 x i32> @llvm.masked.load.nxv4i32.p0(ptr align 1 [[TMP3]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x i32> zeroinitializer)
// LLVM:    ret <vscale x 4 x i32> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_u32,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_u64(
// CPP-LABEL: @_Z19test_svld1_vnum_u64u10__SVBool_tPKml(
svuint64_t test_svld1_vnum_u64(svbool_t pg, const uint64_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[2] x !u64i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 2 x i64> @llvm.masked.load.nxv2i64.p0(ptr align 1 [[TMP3]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x i64> zeroinitializer)
// LLVM:    ret <vscale x 2 x i64> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_u64,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_f16(
// CPP-LABEL: @_Z19test_svld1_vnum_f16u10__SVBool_tPKDhl(
svfloat16_t test_svld1_vnum_f16(svbool_t pg, const float16_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[8] x !cir.f16, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[8] x !cir.f16, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 8 x half> @llvm.masked.load.nxv8f16.p0(ptr align 1 [[TMP3]], <vscale x 8 x i1> [[TMP0]], <vscale x 8 x half> zeroinitializer)
// LLVM:    ret <vscale x 8 x half> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_f16,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_f32(
// CPP-LABEL: @_Z19test_svld1_vnum_f32u10__SVBool_tPKfl(
svfloat32_t test_svld1_vnum_f32(svbool_t pg, const float32_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[4] x !cir.float, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[4] x !cir.float, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 4 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv4i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 4 x float> @llvm.masked.load.nxv4f32.p0(ptr align 1 [[TMP3]], <vscale x 4 x i1> [[TMP0]], <vscale x 4 x float> zeroinitializer)
// LLVM:    ret <vscale x 4 x float> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_f32,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_f64(
// CPP-LABEL: @_Z19test_svld1_vnum_f64u10__SVBool_tPKdl(
svfloat64_t test_svld1_vnum_f64(svbool_t pg, const float64_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[2] x !cir.double, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[2] x !cir.double, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 2 x double> @llvm.masked.load.nxv2f64.p0(ptr align 1 [[TMP3]], <vscale x 2 x i1> [[TMP0]], <vscale x 2 x double> zeroinitializer)
// LLVM:    ret <vscale x 2 x double> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_f64,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_vnum_mf8(
// CPP-LABEL: @_Z19test_svld1_vnum_mf8u10__SVBool_tPKu6__mfp8l(
svmfloat8_t test_svld1_vnum_mf8(svbool_t pg, const mfloat8_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[16] x !cir.mfp8, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[16] x !cir.mfp8, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP1:%.*]] = mul i64 [[TMP0]], [[VNUM:%.*]]
// LLVM:    [[TMP2:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP1]]
// LLVM:    [[TMP3:%.*]] = tail call <vscale x 16 x i8> @llvm.masked.load.nxv16i8.p0(ptr align 1 [[TMP2]], <vscale x 16 x i1> [[PG:%.*]], <vscale x 16 x i8> zeroinitializer)
// LLVM:    ret <vscale x 16 x i8> [[TMP3]]
  return SVE_ACLE_FUNC(svld1_vnum,_mf8,,)(pg, base, vnum);
}

// C-LABEL: @test_svld1_bf16(
// CPP-LABEL: @_Z15test_svld1_bf16u10__SVBool_tPKu6__bf16(
svbfloat16_t test_svld1_bf16(svbool_t pg, const bfloat16_t *base) MODE_ATTR
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[8] x !cir.bf16, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 8 x bfloat> @llvm.masked.load.nxv8bf16.p0(ptr align 1 [[BASE:%.*]], <vscale x 8 x i1> [[TMP0]], <vscale x 8 x bfloat> zeroinitializer)
// LLVM:    ret <vscale x 8 x bfloat> [[TMP1]]
  return SVE_ACLE_FUNC(svld1,_bf16,,)(pg, base);
}

// C-LABEL: @test_svld1_vnum_bf16(
// CPP-LABEL: @_Z20test_svld1_vnum_bf16u10__SVBool_tPKu6__bf16l(
svbfloat16_t test_svld1_vnum_bf16(svbool_t pg, const bfloat16_t *base, int64_t vnum) MODE_ATTR
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[8] x !cir.bf16, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ld1"
// CIR-SAME: -> !cir.vector<[8] x !cir.bf16, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 8 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv8i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[TMP2:%.*]] = mul i64 [[TMP1]], [[VNUM:%.*]]
// LLVM:    [[TMP3:%.*]] = getelementptr [16 x i8], ptr [[BASE:%.*]], i64 [[TMP2]]
// LLVM:    [[TMP4:%.*]] = tail call <vscale x 8 x bfloat> @llvm.masked.load.nxv8bf16.p0(ptr align 1 [[TMP3]], <vscale x 8 x i1> [[TMP0]], <vscale x 8 x bfloat> zeroinitializer)
// LLVM:    ret <vscale x 8 x bfloat> [[TMP4]]
  return SVE_ACLE_FUNC(svld1_vnum,_bf16,,)(pg, base, vnum);
}
