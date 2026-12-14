; RUN: llc -mtriple=amdgpu12.50 -mattr=+real-true16 -amdgpu-enable-delay-alu=false -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu12.51 -mattr=+real-true16 -amdgpu-enable-delay-alu=false -verify-machineinstrs %s -o - | FileCheck %s

; The stochastic conversions replace only the upper two bytes.
; CHECK: v_sqrt_f16
; CHECK: v_nop
; CHECK: s_wait_alu depctr_va_vdst(0)
; CHECK: v_cvt_sr_fp8_f32 {{.*}}byte_sel:2

declare half @llvm.amdgcn.sqrt.f16(half)
declare i32 @llvm.amdgcn.cvt.sr.fp8.f32(float, i32, i32, i32)
define i32 @sr(<2 x half> %x, float %f, i32 %g) {
  %h = extractelement <2 x half> %x, i32 0
  %a = call half @llvm.amdgcn.sqrt.f16(half %h)
  %b = insertelement <2 x half> %x, half %a, i32 0
  %c = bitcast <2 x half> %b to i32
  %d = call i32 @llvm.amdgcn.cvt.sr.fp8.f32(float %f, i32 %g, i32 %c, i32 2)
  %e = call i32 @llvm.amdgcn.cvt.sr.fp8.f32(float %f, i32 %g, i32 %d, i32 3)
  ret i32 %e
}

; Folding the source permutation must preserve the upper-byte write.
; CHECK-LABEL: sr_dpp:
; CHECK: v_sqrt_f16
; CHECK: s_wait_alu depctr_va_vdst(0)
; CHECK-NEXT: v_cvt_sr_fp8_f32_e64_dpp {{.*}}byte_sel:2
declare i32 @llvm.amdgcn.mov.dpp.i32(i32, i32 immarg, i32 immarg, i32 immarg, i1 immarg)
define i32 @sr_dpp(<2 x half> %x, i32 %b, i32 %g) {
  %h = extractelement <2 x half> %x, i32 0
  %a = call half @llvm.amdgcn.sqrt.f16(half %h)
  %i = insertelement <2 x half> %x, half %a, i32 0
  %c = bitcast <2 x half> %i to i32
  %v = call i32 @llvm.amdgcn.mov.dpp.i32(i32 %b, i32 1, i32 15, i32 15, i1 true)
  %f = bitcast i32 %v to float
  %d = call i32 @llvm.amdgcn.cvt.sr.fp8.f32(float %f, i32 %g, i32 %c, i32 2)
  %e = call i32 @llvm.amdgcn.cvt.sr.fp8.f32(float %f, i32 %g, i32 %d, i32 3)
  ret i32 %e
}
