// REQUIRES: aarch64-registered-target

// DEFINE: %{optimize} = opt -S -passes=mem2reg,tailcallelim

// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -fclangir -emit-cir -disable-O0-optnone -o - %s                       | FileCheck %s --check-prefixes=C,CIR %}

// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -fclangir -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM %}
// RUN: %if cir-enabled %{%clang_cc1_cg_arm64_sve -fclangir -emit-llvm -disable-O0-optnone -o - -x c++ %s | %{optimize} | FileCheck %s --check-prefixes=CPP,LLVM %}

// RUN:                   %clang_cc1_cg_arm64_sve           -emit-llvm -disable-O0-optnone -o - %s        | %{optimize} | FileCheck %s --check-prefixes=C,LLVM
// RUN:                   %clang_cc1_cg_arm64_sve           -emit-llvm -disable-O0-optnone -o - -x c++ %s | %{optimize} | FileCheck %s --check-prefixes=CPP,LLVM

// RUN:                   %clang_cc1_cg_arm64_sve                        -S -disable-O0-optnone -Werror -Wall -o /dev/null %s

//=============================================================================
// NOTES
//
// Tests for SVE LDNF1UW intrinsics
//=============================================================================

#include <arm_sve.h>

// C-LABEL: @test_svldnf1uw_s64(
// CPP-LABEL: @_Z18test_svldnf1uw_s64u10__SVBool_tPKj(
svint64_t test_svldnf1uw_s64(svbool_t pg, const uint32_t *base)
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ldnf1"
// CIR-SAME: -> !cir.vector<[2] x !u32i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i32> @llvm.aarch64.sve.ldnf1.nxv2i32.p0(<vscale x 2 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    [[TMP2:%.*]] = zext <vscale x 2 x i32> [[TMP1]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP2]]
  return svldnf1uw_s64(pg, base);
}

// C-LABEL: @test_svldnf1uw_u64(
// CPP-LABEL: @_Z18test_svldnf1uw_u64u10__SVBool_tPKj(
svuint64_t test_svldnf1uw_u64(svbool_t pg, const uint32_t *base)
{
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ldnf1"
// CIR-SAME: -> !cir.vector<[2] x !u32i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[TMP1:%.*]] = tail call <vscale x 2 x i32> @llvm.aarch64.sve.ldnf1.nxv2i32.p0(<vscale x 2 x i1> [[TMP0]], ptr [[BASE:%.*]])
// LLVM:    [[TMP2:%.*]] = zext <vscale x 2 x i32> [[TMP1]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP2]]
  return svldnf1uw_u64(pg, base);
}

// C-LABEL: @test_svldnf1uw_vnum_s64(
// CPP-LABEL: @_Z23test_svldnf1uw_vnum_s64u10__SVBool_tPKjl(
svint64_t test_svldnf1uw_vnum_s64(svbool_t pg, const uint32_t *base, int64_t vnum)
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[2] x !u32i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ldnf1"
// CIR-SAME: -> !cir.vector<[2] x !u32i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !s64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[VSCALE:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[OFFSET:%.*]] = mul i64 [[VSCALE]], [[VNUM:%.*]]
// LLVM:    [[TMP1:%.*]] = getelementptr [8 x i8], ptr [[BASE:%.*]], i64 [[OFFSET]]
// LLVM:    [[TMP2:%.*]] = tail call <vscale x 2 x i32> @llvm.aarch64.sve.ldnf1.nxv2i32.p0(<vscale x 2 x i1> [[TMP0]], ptr [[TMP1]])
// LLVM:    [[TMP3:%.*]] = zext <vscale x 2 x i32> [[TMP2]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP3]]
  return svldnf1uw_vnum_s64(pg, base, vnum);
}

// C-LABEL: @test_svldnf1uw_vnum_u64(
// CPP-LABEL: @_Z23test_svldnf1uw_vnum_u64u10__SVBool_tPKjl(
svuint64_t test_svldnf1uw_vnum_u64(svbool_t pg, const uint32_t *base, int64_t vnum)
{
// CIR: cir.ptr_stride
// CIR-SAME: !cir.ptr<!cir.vector<[2] x !u32i, sve_data>>
// CIR: cir.call_llvm_intrinsic "aarch64.sve.ldnf1"
// CIR-SAME: -> !cir.vector<[2] x !u32i, sve_data>
// CIR: cir.cast integral
// CIR-SAME: -> !cir.vector<[2] x !u64i, sve_data>

// LLVM:    [[TMP0:%.*]] = tail call <vscale x 2 x i1> @llvm.aarch64.sve.convert.from.svbool.nxv2i1(<vscale x 16 x i1> [[PG:%.*]])
// LLVM:    [[VSCALE:%.*]] = tail call i64 @llvm.vscale.i64()
// LLVM:    [[OFFSET:%.*]] = mul i64 [[VSCALE]], [[VNUM:%.*]]
// LLVM:    [[TMP1:%.*]] = getelementptr [8 x i8], ptr [[BASE:%.*]], i64 [[OFFSET]]
// LLVM:    [[TMP2:%.*]] = tail call <vscale x 2 x i32> @llvm.aarch64.sve.ldnf1.nxv2i32.p0(<vscale x 2 x i1> [[TMP0]], ptr [[TMP1]])
// LLVM:    [[TMP3:%.*]] = zext <vscale x 2 x i32> [[TMP2]] to <vscale x 2 x i64>
// LLVM:    ret <vscale x 2 x i64> [[TMP3]]
  return svldnf1uw_vnum_u64(pg, base, vnum);
}
