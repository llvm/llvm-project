; RUN: not llc -global-isel=0 -mtriple=amdgpu6.00 -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s
; RUN: not llc -global-isel=1 -mtriple=amdgpu6.00 -filetype=null < %s 2>&1 | FileCheck --implicit-check-not=error: %s

; CHECK: error: {{.*}} llvm.amdgcn.exp2.f16 requires target feature '16-bit-insts'
define half @exp2_f16(half %x) {
  %r = call half @llvm.amdgcn.exp2.f16(half %x)
  ret half %r
}

; CHECK: error: {{.*}} llvm.amdgcn.exp2.bf16 requires target feature 'bf16-trans-insts'
define bfloat @exp2_bf16(bfloat %x) {
  %r = call bfloat @llvm.amdgcn.exp2.bf16(bfloat %x)
  ret bfloat %r
}

; CHECK: error: {{.*}} llvm.amdgcn.exp2.f16.f32 requires target feature 'half-precision-exp-insts'
define half @exp2_f16_f32(float %x) {
  %r = call half @llvm.amdgcn.exp2.f16.f32(float %x)
  ret half %r
}

; CHECK: error: {{.*}} llvm.amdgcn.exp2.bf16.f32 requires target feature 'half-precision-exp-insts'
define bfloat @exp2_bf16_f32(float %x) {
  %r = call bfloat @llvm.amdgcn.exp2.bf16.f32(float %x)
  ret bfloat %r
}
