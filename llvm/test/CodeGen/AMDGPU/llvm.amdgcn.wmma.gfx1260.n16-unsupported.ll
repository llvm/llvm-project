; RUN: not llc -mtriple=amdgpu12.60 -global-isel=0 -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -mtriple=amdgpu12.60 -global-isel=1 -global-isel-abort=2 -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -mtriple=amdgpu12.5 -global-isel=0 -filetype=null < %s 2>&1 | FileCheck %s
; RUN: not llc -mtriple=amdgpu12.5 -global-isel=1 -global-isel-abort=2 -filetype=null < %s 2>&1 | FileCheck %s
;
; These cases map one-to-one to the unsupported TableGen instruction profiles.
; CHECK: llvm.amdgcn.wmma.f32.16x16x32.bf16 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.bf16.16x16x32.bf16 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.bf16f32.16x16x32.bf16 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f32.16x16x32.f16 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f16.16x16x32.f16 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f32.16x16x64.fp8.fp8 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f32.16x16x64.fp8.bf8 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f32.16x16x64.bf8.fp8 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f32.16x16x64.bf8.bf8 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f16.16x16x64.fp8.fp8 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f16.16x16x64.fp8.bf8 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f16.16x16x64.bf8.fp8 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f16.16x16x64.bf8.bf8 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.i32.16x16x64.iu8 requires target feature 'wmma-n16-insts'
; CHECK: llvm.amdgcn.wmma.f32.16x16x128.fp8.fp8 requires target feature 'wmma-16x16x128fp8-insts'
; CHECK: llvm.amdgcn.wmma.f32.16x16x128.fp8.bf8 requires target feature 'wmma-16x16x128fp8-insts'
; CHECK: llvm.amdgcn.wmma.f32.16x16x128.bf8.fp8 requires target feature 'wmma-16x16x128fp8-insts'
; CHECK: llvm.amdgcn.wmma.f32.16x16x128.bf8.bf8 requires target feature 'wmma-16x16x128fp8-insts'
; CHECK: llvm.amdgcn.wmma.f16.16x16x128.fp8.fp8 requires target feature 'wmma-16x16x128fp8-insts'
; CHECK: llvm.amdgcn.wmma.f16.16x16x128.fp8.bf8 requires target feature 'wmma-16x16x128fp8-insts'
; CHECK: llvm.amdgcn.wmma.f16.16x16x128.bf8.fp8 requires target feature 'wmma-16x16x128fp8-insts'
; CHECK: llvm.amdgcn.wmma.f16.16x16x128.bf8.bf8 requires target feature 'wmma-16x16x128fp8-insts'
; CHECK: llvm.amdgcn.wmma.f32.32x16x128.f4 requires target feature 'wmma-f4-insts'
; CHECK: llvm.amdgcn.wmma.scale.f32.32x16x128.f4 requires target feature 'wmma-f4-insts'
; CHECK: llvm.amdgcn.wmma.scale16.f32.32x16x128.f4 requires target feature 'wmma-f4-insts'
; CHECK-COUNT-9: llvm.amdgcn.wmma.f32.16x16x128.f8f6f4 requires target feature 'wmma-n16-insts'
; CHECK-COUNT-9: llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4 requires target feature 'wmma-n16-insts'
; CHECK-COUNT-9: llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4 requires target feature 'wmma-n16-insts'

define <8 x float> @fixed_02_f32_16x16x32_bf16(<16 x bfloat> %a, <16 x bfloat> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.bf16.v8f32.v16bf16(<16 x bfloat> %a, <16 x bfloat> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x bfloat> @fixed_03_bf16_16x16x32_bf16(<16 x bfloat> %a, <16 x bfloat> %b, <8 x bfloat> %acc) {
  %result = call <8 x bfloat> @llvm.amdgcn.wmma.bf16.16x16x32.bf16.v8bf16.v16bf16(<16 x bfloat> %a, <16 x bfloat> %b, i16 0, <8 x bfloat> %acc, i1 false, i1 true)
  ret <8 x bfloat> %result
}

define <8 x bfloat> @fixed_04_bf16f32_16x16x32_bf16(<16 x bfloat> %a, <16 x bfloat> %b, <8 x float> %acc) {
  %result = call <8 x bfloat> @llvm.amdgcn.wmma.bf16f32.16x16x32.bf16.v8bf16.v16bf16.v8f32(<16 x bfloat> %a, <16 x bfloat> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x bfloat> %result
}

define <8 x float> @fixed_05_f32_16x16x32_f16(<16 x half> %a, <16 x half> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x32.f16.v8f32.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x half> @fixed_06_f16_16x16x32_f16(<16 x half> %a, <16 x half> %b, <8 x half> %acc) {
  %result = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x32.f16.v8f16.v16f16(<16 x half> %a, <16 x half> %b, i16 0, <8 x half> %acc, i1 false, i1 true)
  ret <8 x half> %result
}

define <8 x float> @fixed_07_f32_16x16x64_fp8_fp8(<8 x i32> %a, <8 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x64.fp8.fp8.v8f32.v8i32(<8 x i32> %a, <8 x i32> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x float> @fixed_08_f32_16x16x64_fp8_bf8(<8 x i32> %a, <8 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x64.fp8.bf8.v8f32.v8i32(<8 x i32> %a, <8 x i32> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x float> @fixed_09_f32_16x16x64_bf8_fp8(<8 x i32> %a, <8 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x64.bf8.fp8.v8f32.v8i32(<8 x i32> %a, <8 x i32> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x float> @fixed_10_f32_16x16x64_bf8_bf8(<8 x i32> %a, <8 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x64.bf8.bf8.v8f32.v8i32(<8 x i32> %a, <8 x i32> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x half> @fixed_11_f16_16x16x64_fp8_fp8(<8 x i32> %a, <8 x i32> %b, <8 x half> %acc) {
  %result = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x64.fp8.fp8.v8f16.v8i32(<8 x i32> %a, <8 x i32> %b, i16 0, <8 x half> %acc, i1 false, i1 true)
  ret <8 x half> %result
}

define <8 x half> @fixed_12_f16_16x16x64_fp8_bf8(<8 x i32> %a, <8 x i32> %b, <8 x half> %acc) {
  %result = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x64.fp8.bf8.v8f16.v8i32(<8 x i32> %a, <8 x i32> %b, i16 0, <8 x half> %acc, i1 false, i1 true)
  ret <8 x half> %result
}

define <8 x half> @fixed_13_f16_16x16x64_bf8_fp8(<8 x i32> %a, <8 x i32> %b, <8 x half> %acc) {
  %result = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x64.bf8.fp8.v8f16.v8i32(<8 x i32> %a, <8 x i32> %b, i16 0, <8 x half> %acc, i1 false, i1 true)
  ret <8 x half> %result
}

define <8 x half> @fixed_14_f16_16x16x64_bf8_bf8(<8 x i32> %a, <8 x i32> %b, <8 x half> %acc) {
  %result = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x64.bf8.bf8.v8f16.v8i32(<8 x i32> %a, <8 x i32> %b, i16 0, <8 x half> %acc, i1 false, i1 true)
  ret <8 x half> %result
}

define <8 x i32> @fixed_15_i32_16x16x64_iu8(<8 x i32> %a, <8 x i32> %b, <8 x i32> %acc) {
  %result = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x64.iu8.v8i32.v8i32(i1 false, <8 x i32> %a, i1 false, <8 x i32> %b, <8 x i32> %acc, i1 false, i1 true)
  ret <8 x i32> %result
}

define <8 x float> @fixed_16_f32_16x16x128_fp8_fp8(<16 x i32> %a, <16 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.fp8.fp8.v8f32.v16i32(<16 x i32> %a, <16 x i32> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x float> @fixed_17_f32_16x16x128_fp8_bf8(<16 x i32> %a, <16 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.fp8.bf8.v8f32.v16i32(<16 x i32> %a, <16 x i32> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x float> @fixed_18_f32_16x16x128_bf8_fp8(<16 x i32> %a, <16 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.bf8.fp8.v8f32.v16i32(<16 x i32> %a, <16 x i32> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x float> @fixed_19_f32_16x16x128_bf8_bf8(<16 x i32> %a, <16 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.bf8.bf8.v8f32.v16i32(<16 x i32> %a, <16 x i32> %b, i16 0, <8 x float> %acc, i1 false, i1 true)
  ret <8 x float> %result
}

define <8 x half> @fixed_20_f16_16x16x128_fp8_fp8(<16 x i32> %a, <16 x i32> %b, <8 x half> %acc) {
  %result = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x128.fp8.fp8.v8f16.v16i32(<16 x i32> %a, <16 x i32> %b, i16 0, <8 x half> %acc, i1 false, i1 true)
  ret <8 x half> %result
}

define <8 x half> @fixed_21_f16_16x16x128_fp8_bf8(<16 x i32> %a, <16 x i32> %b, <8 x half> %acc) {
  %result = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x128.fp8.bf8.v8f16.v16i32(<16 x i32> %a, <16 x i32> %b, i16 0, <8 x half> %acc, i1 false, i1 true)
  ret <8 x half> %result
}

define <8 x half> @fixed_22_f16_16x16x128_bf8_fp8(<16 x i32> %a, <16 x i32> %b, <8 x half> %acc) {
  %result = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x128.bf8.fp8.v8f16.v16i32(<16 x i32> %a, <16 x i32> %b, i16 0, <8 x half> %acc, i1 false, i1 true)
  ret <8 x half> %result
}

define <8 x half> @fixed_23_f16_16x16x128_bf8_bf8(<16 x i32> %a, <16 x i32> %b, <8 x half> %acc) {
  %result = call <8 x half> @llvm.amdgcn.wmma.f16.16x16x128.bf8.bf8.v8f16.v16i32(<16 x i32> %a, <16 x i32> %b, i16 0, <8 x half> %acc, i1 false, i1 true)
  ret <8 x half> %result
}

define <16 x float> @fixed_24_f32_32x16x128_f4(<16 x i32> %a, <8 x i32> %b, <16 x float> %acc) {
  %result = call <16 x float> @llvm.amdgcn.wmma.f32.32x16x128.f4.v16i32.v8i32.v16f32(<16 x i32> %a, <8 x i32> %b, i16 0, <16 x float> %acc)
  ret <16 x float> %result
}

define <16 x float> @fixed_25_scale_f32_32x16x128_f4(<16 x i32> %a, <8 x i32> %b, <16 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <16 x float> @llvm.amdgcn.wmma.scale.f32.32x16x128.f4.v16f32.v16i32.v8i32(<16 x i32> %a, <8 x i32> %b, i16 0, <16 x float> %acc, i32 1, i32 0, i32 %scale_a, i32 1, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <16 x float> %result
}

define <16 x float> @fixed_26_scale16_f32_32x16x128_f4(<16 x i32> %a, <8 x i32> %b, <16 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <16 x float> @llvm.amdgcn.wmma.scale16.f32.32x16x128.f4.v16f32.v16i32.v8i32(<16 x i32> %a, <8 x i32> %b, i16 0, <16 x float> %acc, i32 1, i32 0, i64 %scale_a, i32 1, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <16 x float> %result
}

define <8 x float> @format_01_unscaled_f8_f8(<16 x i32> %a, <16 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v16i32.v16i32(i32 0, <16 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %acc)
  ret <8 x float> %result
}

define <8 x float> @format_02_unscaled_f8_f6(<16 x i32> %a, <12 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v16i32.v12i32(i32 0, <16 x i32> %a, i32 2, <12 x i32> %b, i16 0, <8 x float> %acc)
  ret <8 x float> %result
}

define <8 x float> @format_03_unscaled_f8_f4(<16 x i32> %a, <8 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v16i32.v8i32(i32 0, <16 x i32> %a, i32 4, <8 x i32> %b, i16 0, <8 x float> %acc)
  ret <8 x float> %result
}

define <8 x float> @format_04_unscaled_f6_f8(<12 x i32> %a, <16 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v12i32.v16i32(i32 2, <12 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %acc)
  ret <8 x float> %result
}

define <8 x float> @format_05_unscaled_f6_f6(<12 x i32> %a, <12 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v12i32.v12i32(i32 2, <12 x i32> %a, i32 2, <12 x i32> %b, i16 0, <8 x float> %acc)
  ret <8 x float> %result
}

define <8 x float> @format_06_unscaled_f6_f4(<12 x i32> %a, <8 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v12i32.v8i32(i32 2, <12 x i32> %a, i32 4, <8 x i32> %b, i16 0, <8 x float> %acc)
  ret <8 x float> %result
}

define <8 x float> @format_07_unscaled_f4_f8(<8 x i32> %a, <16 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v8i32.v16i32(i32 4, <8 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %acc)
  ret <8 x float> %result
}

define <8 x float> @format_08_unscaled_f4_f6(<8 x i32> %a, <12 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v8i32.v12i32(i32 4, <8 x i32> %a, i32 2, <12 x i32> %b, i16 0, <8 x float> %acc)
  ret <8 x float> %result
}

define <8 x float> @format_09_unscaled_f4_f4(<8 x i32> %a, <8 x i32> %b, <8 x float> %acc) {
  %result = call <8 x float> @llvm.amdgcn.wmma.f32.16x16x128.f8f6f4.v8f32.v8i32.v8i32(i32 4, <8 x i32> %a, i32 4, <8 x i32> %b, i16 0, <8 x float> %acc)
  ret <8 x float> %result
}

define <8 x float> @format_10_scale_f8_f8(<16 x i32> %a, <16 x i32> %b, <8 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v16i32.v16i32(i32 0, <16 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i32 %scale_a, i32 0, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_11_scale_f8_f6(<16 x i32> %a, <12 x i32> %b, <8 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v16i32.v12i32(i32 0, <16 x i32> %a, i32 2, <12 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i32 %scale_a, i32 0, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_12_scale_f8_f4(<16 x i32> %a, <8 x i32> %b, <8 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v16i32.v8i32(i32 0, <16 x i32> %a, i32 4, <8 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i32 %scale_a, i32 0, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_13_scale_f6_f8(<12 x i32> %a, <16 x i32> %b, <8 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v12i32.v16i32(i32 2, <12 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i32 %scale_a, i32 0, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_14_scale_f6_f6(<12 x i32> %a, <12 x i32> %b, <8 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v12i32.v12i32(i32 2, <12 x i32> %a, i32 2, <12 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i32 %scale_a, i32 0, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_15_scale_f6_f4(<12 x i32> %a, <8 x i32> %b, <8 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v12i32.v8i32(i32 2, <12 x i32> %a, i32 4, <8 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i32 %scale_a, i32 0, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_16_scale_f4_f8(<8 x i32> %a, <16 x i32> %b, <8 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v8i32.v16i32(i32 4, <8 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i32 %scale_a, i32 0, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_17_scale_f4_f6(<8 x i32> %a, <12 x i32> %b, <8 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v8i32.v12i32(i32 4, <8 x i32> %a, i32 2, <12 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i32 %scale_a, i32 0, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_18_scale_f4_f4(<8 x i32> %a, <8 x i32> %b, <8 x float> %acc, i32 %scale_a, i32 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale.f32.16x16x128.f8f6f4.v8f32.v8i32.v8i32(i32 4, <8 x i32> %a, i32 4, <8 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i32 %scale_a, i32 0, i32 0, i32 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_19_scale16_f8_f8(<16 x i32> %a, <16 x i32> %b, <8 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4.v8f32.v16i32.v16i32(i32 0, <16 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i64 %scale_a, i32 0, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_20_scale16_f8_f6(<16 x i32> %a, <12 x i32> %b, <8 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4.v8f32.v16i32.v12i32(i32 0, <16 x i32> %a, i32 2, <12 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i64 %scale_a, i32 0, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_21_scale16_f8_f4(<16 x i32> %a, <8 x i32> %b, <8 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4.v8f32.v16i32.v8i32(i32 0, <16 x i32> %a, i32 4, <8 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i64 %scale_a, i32 0, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_22_scale16_f6_f8(<12 x i32> %a, <16 x i32> %b, <8 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4.v8f32.v12i32.v16i32(i32 2, <12 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i64 %scale_a, i32 0, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_23_scale16_f6_f6(<12 x i32> %a, <12 x i32> %b, <8 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4.v8f32.v12i32.v12i32(i32 2, <12 x i32> %a, i32 2, <12 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i64 %scale_a, i32 0, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_24_scale16_f6_f4(<12 x i32> %a, <8 x i32> %b, <8 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4.v8f32.v12i32.v8i32(i32 2, <12 x i32> %a, i32 4, <8 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i64 %scale_a, i32 0, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_25_scale16_f4_f8(<8 x i32> %a, <16 x i32> %b, <8 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4.v8f32.v8i32.v16i32(i32 4, <8 x i32> %a, i32 0, <16 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i64 %scale_a, i32 0, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_26_scale16_f4_f6(<8 x i32> %a, <12 x i32> %b, <8 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4.v8f32.v8i32.v12i32(i32 4, <8 x i32> %a, i32 2, <12 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i64 %scale_a, i32 0, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

define <8 x float> @format_27_scale16_f4_f4(<8 x i32> %a, <8 x i32> %b, <8 x float> %acc, i64 %scale_a, i64 %scale_b) {
  %result = call <8 x float> @llvm.amdgcn.wmma.scale16.f32.16x16x128.f8f6f4.v8f32.v8i32.v8i32(i32 4, <8 x i32> %a, i32 4, <8 x i32> %b, i16 0, <8 x float> %acc, i32 0, i32 0, i64 %scale_a, i32 0, i32 0, i64 %scale_b, i1 false, i1 false)
  ret <8 x float> %result
}

