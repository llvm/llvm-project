; RUN: llvm-as < %s | llvm-dis | FileCheck %s --implicit-check-not=fdot2c

define float @no_clamp(<2 x bfloat> %a, <2 x bfloat> %b, float %c) {
; CHECK-LABEL: define float @no_clamp(
; CHECK-NEXT:    %dot = call float @llvm.amdgcn.fdot2.f32.bf16(<2 x bfloat> %a, <2 x bfloat> %b, float %c, i1 false)
; CHECK-NEXT:    ret float %dot
  %dot = call float @llvm.amdgcn.fdot2c.f32.bf16(<2 x bfloat> %a, <2 x bfloat> %b, float %c, i1 false)
  ret float %dot
}

define float @clamp(<2 x bfloat> %a, <2 x bfloat> %b, float %c) {
; CHECK-LABEL: define float @clamp(
; CHECK-NEXT:    %dot = call float @llvm.amdgcn.fdot2.f32.bf16(<2 x bfloat> %a, <2 x bfloat> %b, float %c, i1 true)
; CHECK-NEXT:    ret float %dot
  %dot = call float @llvm.amdgcn.fdot2c.f32.bf16(<2 x bfloat> %a, <2 x bfloat> %b, float %c, i1 true)
  ret float %dot
}

declare float @llvm.amdgcn.fdot2c.f32.bf16(<2 x bfloat>, <2 x bfloat>, float, i1 immarg)
; CHECK: declare float @llvm.amdgcn.fdot2.f32.bf16(<2 x bfloat>, <2 x bfloat>, float, i1 immarg)
