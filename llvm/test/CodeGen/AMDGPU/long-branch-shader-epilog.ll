; RUN: llc -mtriple=amdgpu11.00-mesa-mesa3d -global-isel=1 -amdgpu-s-branch-bits=5 -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu11.00-mesa-mesa3d -global-isel=1 -stop-after=si-pre-emit-peephole -verify-machineinstrs %s -o - | FileCheck %s --check-prefix=MIR

; Both scalar outputs must survive the jump to the shared epilog.
; GlobalISel makes the uses on the return implicit.
; MIR: liveins: {{.*}}$sgpr0
; MIR: SI_RETURN_TO_EPILOG implicit $sgpr0, implicit $sgpr1, implicit $vgpr0
; CHECK-LABEL: ps:
; CHECK: s_mov_b32 s0, 3
; CHECK: s_mov_b32 s1, 2
; CHECK-NOT: s_getpc_b64 s[0:1]
; CHECK: s_getpc_b64 s[{{([2-9]|[1-9][0-9]+)}}:
; CHECK: s_setpc_b64

declare float @llvm.amdgcn.rcp.f32(float)
define amdgpu_ps {i32, i32, float} @ps(i32 inreg %s, <4 x float> %vec) {
entry:
  %p = icmp eq i32 %s, 1
  br i1 %p, label %first, label %other
first:
  %f = extractelement <4 x float> %vec, i32 0
  %x = insertvalue {i32, i32, float} {i32 3, i32 2, float poison}, float %f, 2
  ret {i32, i32, float} %x
other:
  %k = and i32 %s, 3
  %a = extractelement <4 x float> %vec, i32 3
  %v = call float @llvm.amdgcn.rcp.f32(float %a)
  %tuple = insertelement <4 x float> %vec, float %v, i32 3
  %u0 = extractelement <4 x float> %tuple, i32 %k

  %u1 = fadd float %u0, 1.0
  %u2 = fadd float %u1, 1.0
  %u3 = fadd float %u2, 1.0
  %u4 = fadd float %u3, 1.0
  %u5 = fadd float %u4, 1.0
  %u6 = fadd float %u5, 1.0
  %y = insertvalue {i32, i32, float} {i32 33, i32 22, float poison}, float %u6, 2
  ret {i32, i32, float} %y
}
