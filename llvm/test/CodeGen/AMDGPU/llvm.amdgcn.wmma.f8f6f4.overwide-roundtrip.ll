; RUN: llc -O0 -mtriple=amdgpu12.50 -global-isel=0 < %s | llvm-mc -triple=amdgpu12.50 -show-encoding | FileCheck %s --check-prefix=GFX1250
; RUN: llc -O0 -mtriple=amdgpu12.50 -global-isel=1 -global-isel-abort=1 < %s | llvm-mc -triple=amdgpu12.50 -show-encoding | FileCheck %s --check-prefix=GFX1250
; RUN: llc -O0 -mtriple=amdgpu12.50s -global-isel=0 < %s | llvm-mc -triple=amdgpu12.50s -show-encoding | FileCheck %s --check-prefix=GFX1250S
; RUN: llc -O0 -mtriple=amdgpu12.50s -global-isel=1 -global-isel-abort=1 < %s | llvm-mc -triple=amdgpu12.50s -show-encoding | FileCheck %s --check-prefix=GFX1250S

define <8 x float> @wmma_fp4_overwide(<16 x i32> %a, <16 x i32> %b,
                                      <8 x float> %c) {
; GFX1250-LABEL: wmma_fp4_overwide:
; GFX1250: v_wmma_f32_16x16x128_f8f6f4 {{[^,]+}}, v[16:31], v[32:47],
; GFX1250-SAME: matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP4 ; encoding: [
;
; GFX1250S-LABEL: wmma_fp4_overwide:
; GFX1250S: v_wmma_scale_f32_16x16x128_f8f6f4 {{[^,]+}}, v[16:31], v[32:47],
; GFX1250S-SAME: matrix_a_fmt:MATRIX_FMT_FP4 matrix_b_fmt:MATRIX_FMT_FP4 ; encoding: [
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v16i32.v16i32(i32 4, <16 x i32> %a, i32 4, <16 x i32> %b, i16 0, <8 x float> %c)
  ret <8 x float> %result
}
