; RUN: llc -mtriple=amdgpu12.50 -stop-after=finalize-isel < %s | FileCheck %s

; MODE.FP16_OVFL applies to conversions with an f16 or bf16 result and to
; conversions to fp8 or bf8, so they read the mode register. Conversions to f32
; do not.

; CHECK-LABEL: name: cvt_pk_f16_f32
; CHECK: V_CVT_PK_F16_F32_e64 {{.*}}, implicit $mode, implicit $exec
define <2 x half> @cvt_pk_f16_f32(<2 x float> %src) {
  %cvt = fptrunc <2 x float> %src to <2 x half>
  ret <2 x half> %cvt
}

; CHECK-LABEL: name: cvt_pk_bf16_f32
; CHECK: V_CVT_PK_BF16_F32_e64 {{.*}}, implicit $mode, implicit $exec
define <2 x bfloat> @cvt_pk_bf16_f32(<2 x float> %src) {
  %cvt = fptrunc <2 x float> %src to <2 x bfloat>
  ret <2 x bfloat> %cvt
}

; CHECK-LABEL: name: cvt_sr_pk_f16_f32
; CHECK: V_CVT_SR_PK_F16_F32_e64 {{.*}}, implicit $mode, implicit $exec
define <2 x half> @cvt_sr_pk_f16_f32(float %a, float %b, i32 %sr) {
  %cvt = call <2 x half> @llvm.amdgcn.cvt.sr.pk.f16.f32(float %a, float %b, i32 %sr)
  ret <2 x half> %cvt
}

; CHECK-LABEL: name: cvt_sr_pk_bf16_f32
; CHECK: V_CVT_SR_PK_BF16_F32_e64 {{.*}}, implicit $mode, implicit $exec
define <2 x bfloat> @cvt_sr_pk_bf16_f32(float %a, float %b, i32 %sr) {
  %cvt = call <2 x bfloat> @llvm.amdgcn.cvt.sr.pk.bf16.f32(float %a, float %b, i32 %sr)
  ret <2 x bfloat> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk8_f16_fp8
; CHECK: V_CVT_SCALE_PK8_F16_FP8_e64 {{.*}}, implicit $mode, implicit $exec
define <8 x half> @cvt_scale_pk8_f16_fp8(<2 x i32> %src, i32 %scale) {
  %cvt = call <8 x half> @llvm.amdgcn.cvt.scale.pk8.f16.fp8(<2 x i32> %src, i32 %scale, i32 0)
  ret <8 x half> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk8_f16_bf8
; CHECK: V_CVT_SCALE_PK8_F16_BF8_e64 {{.*}}, implicit $mode, implicit $exec
define <8 x half> @cvt_scale_pk8_f16_bf8(<2 x i32> %src, i32 %scale) {
  %cvt = call <8 x half> @llvm.amdgcn.cvt.scale.pk8.f16.bf8(<2 x i32> %src, i32 %scale, i32 0)
  ret <8 x half> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk8_f16_fp4
; CHECK: V_CVT_SCALE_PK8_F16_FP4_e64 {{.*}}, implicit $mode, implicit $exec
define <8 x half> @cvt_scale_pk8_f16_fp4(i32 %src, i32 %scale) {
  %cvt = call <8 x half> @llvm.amdgcn.cvt.scale.pk8.f16.fp4(i32 %src, i32 %scale, i32 0)
  ret <8 x half> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk16_f16_fp6
; CHECK: V_CVT_SCALE_PK16_F16_FP6_e64 {{.*}}, implicit $mode, implicit $exec
define <16 x half> @cvt_scale_pk16_f16_fp6(<3 x i32> %src, i32 %scale) {
  %cvt = call <16 x half> @llvm.amdgcn.cvt.scale.pk16.f16.fp6(<3 x i32> %src, i32 %scale, i32 0)
  ret <16 x half> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk16_f16_bf6
; CHECK: V_CVT_SCALE_PK16_F16_BF6_e64 {{.*}}, implicit $mode, implicit $exec
define <16 x half> @cvt_scale_pk16_f16_bf6(<3 x i32> %src, i32 %scale) {
  %cvt = call <16 x half> @llvm.amdgcn.cvt.scale.pk16.f16.bf6(<3 x i32> %src, i32 %scale, i32 0)
  ret <16 x half> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk8_bf16_fp8
; CHECK: V_CVT_SCALE_PK8_BF16_FP8_e64 {{.*}}, implicit $mode, implicit $exec
define <8 x bfloat> @cvt_scale_pk8_bf16_fp8(<2 x i32> %src, i32 %scale) {
  %cvt = call <8 x bfloat> @llvm.amdgcn.cvt.scale.pk8.bf16.fp8(<2 x i32> %src, i32 %scale, i32 0)
  ret <8 x bfloat> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk8_bf16_bf8
; CHECK: V_CVT_SCALE_PK8_BF16_BF8_e64 {{.*}}, implicit $mode, implicit $exec
define <8 x bfloat> @cvt_scale_pk8_bf16_bf8(<2 x i32> %src, i32 %scale) {
  %cvt = call <8 x bfloat> @llvm.amdgcn.cvt.scale.pk8.bf16.bf8(<2 x i32> %src, i32 %scale, i32 0)
  ret <8 x bfloat> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk8_bf16_fp4
; CHECK: V_CVT_SCALE_PK8_BF16_FP4_e64 {{.*}}, implicit $mode, implicit $exec
define <8 x bfloat> @cvt_scale_pk8_bf16_fp4(i32 %src, i32 %scale) {
  %cvt = call <8 x bfloat> @llvm.amdgcn.cvt.scale.pk8.bf16.fp4(i32 %src, i32 %scale, i32 0)
  ret <8 x bfloat> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk16_bf16_fp6
; CHECK: V_CVT_SCALE_PK16_BF16_FP6_e64 {{.*}}, implicit $mode, implicit $exec
define <16 x bfloat> @cvt_scale_pk16_bf16_fp6(<3 x i32> %src, i32 %scale) {
  %cvt = call <16 x bfloat> @llvm.amdgcn.cvt.scale.pk16.bf16.fp6(<3 x i32> %src, i32 %scale, i32 0)
  ret <16 x bfloat> %cvt
}

; CHECK-LABEL: name: cvt_scale_pk16_bf16_bf6
; CHECK: V_CVT_SCALE_PK16_BF16_BF6_e64 {{.*}}, implicit $mode, implicit $exec
define <16 x bfloat> @cvt_scale_pk16_bf16_bf6(<3 x i32> %src, i32 %scale) {
  %cvt = call <16 x bfloat> @llvm.amdgcn.cvt.scale.pk16.bf16.bf6(<3 x i32> %src, i32 %scale, i32 0)
  ret <16 x bfloat> %cvt
}

; CHECK-LABEL: name: cvt_pk_fp8_f16
; CHECK: V_CVT_PK_FP8_F16_{{[a-z0-9_]+}} {{.*}}, implicit $mode, implicit $exec
define i16 @cvt_pk_fp8_f16(<2 x half> %src) {
  %cvt = call i16 @llvm.amdgcn.cvt.pk.fp8.f16(<2 x half> %src)
  ret i16 %cvt
}

; CHECK-LABEL: name: cvt_sr_fp8_f16
; CHECK: V_CVT_SR_FP8_F16_{{[a-z0-9_]+}} {{.*}}, implicit $mode, implicit $exec
define i32 @cvt_sr_fp8_f16(half %src, i32 %sr, i32 %old) {
  %cvt = call i32 @llvm.amdgcn.cvt.sr.fp8.f16(half %src, i32 %sr, i32 %old, i32 0)
  ret i32 %cvt
}

; CHECK-LABEL: name: cvt_pk_bf8_f16
; CHECK: V_CVT_PK_BF8_F16_{{[a-z0-9_]+}} {{.*}}, implicit $mode, implicit $exec
define i16 @cvt_pk_bf8_f16(<2 x half> %src) {
  %cvt = call i16 @llvm.amdgcn.cvt.pk.bf8.f16(<2 x half> %src)
  ret i16 %cvt
}

; CHECK-LABEL: name: cvt_sr_bf8_f16
; CHECK: V_CVT_SR_BF8_F16_{{[a-z0-9_]+}} {{.*}}, implicit $mode, implicit $exec
define i32 @cvt_sr_bf8_f16(half %src, i32 %sr, i32 %old) {
  %cvt = call i32 @llvm.amdgcn.cvt.sr.bf8.f16(half %src, i32 %sr, i32 %old, i32 0)
  ret i32 %cvt
}

; CHECK-LABEL: name: cvt_scale_pk8_f32_fp8
; CHECK: V_CVT_SCALE_PK8_F32_FP8_e64 {{[^$]*}}implicit $exec
define <8 x float> @cvt_scale_pk8_f32_fp8(<2 x i32> %src, i32 %scale) {
  %cvt = call <8 x float> @llvm.amdgcn.cvt.scale.pk8.f32.fp8(<2 x i32> %src, i32 %scale, i32 0)
  ret <8 x float> %cvt
}
