; RUN: llc -mtriple=amdgpu11.00-mesa-mesa3d -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu11.00-mesa-mesa3d -mattr=+wavefrontsize64 -verify-machineinstrs %s -o - | FileCheck %s

; Discard moves the return to a shared exit after the early endpgm.
; An empty EXEC bypasses the body and its VA_VDST wait. Protect the
; reciprocal before the color export epilog can read its result.
; CHECK-LABEL: ps:
; CHECK: v_rcp_f32
; CHECK: s_cbranch_execz [[RESTORE:\.LBB[0-9]+_[0-9]+]]
; CHECK: [[RESTORE]]:
; CHECK: s_branch [[EXIT:\.LBB[0-9]+_[0-9]+]]
; CHECK: [[EXIT]]:
; CHECK: s_waitcnt_depctr depctr_va_vdst(0)
; CHECK-NEXT: ; return to shader part epilog

declare void @llvm.amdgcn.kill(i1)
declare float @llvm.amdgcn.rcp.f32(float)
define amdgpu_ps float @ps(float %x) {
  %keep = fcmp ogt float %x, 0.0
  call void @llvm.amdgcn.kill(i1 %keep)
  %cond = fcmp olt float %x, 1.0
  %t = call float @llvm.amdgcn.rcp.f32(float %x)
  br i1 %cond, label %body, label %end
body:
  %z1 = fmul float %t, %t
  %z2 = fmul float %z1, %z1
  %z3 = fmul float %z2, %z2
  %z4 = fmul float %z3, %z3
  %u = fmul float %z4, %z4
  br label %end
end:
  %o = phi float [ %t, %0 ], [ %u, %body ]
  ret float %o
}
