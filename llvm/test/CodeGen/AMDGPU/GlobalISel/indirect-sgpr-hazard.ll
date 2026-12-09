; RUN: llc -mtriple=amdgpu12.00-mesa-mesa3d -global-isel -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu12.01-mesa-mesa3d -global-isel -verify-machineinstrs %s -o - | FileCheck %s

; For i == 0 the move reads s2 although it encodes s0.
; CHECK-LABEL: read:
; CHECK: s_add_co_i32 s2, s2, 1
; CHECK: s_wait_alu depctr_sa_sdst(0)
; CHECK-NEXT: s_movrels_b32
define amdgpu_ps void @read(<4 x i32> inreg %v, ptr addrspace(1) inreg %out, i32 inreg %i, i32 %x) {
  %a = extractelement <4 x i32> %v, i32 2
  %mix = add i32 %x, %a
  %c = add i32 %a, 1
  %w = insertelement <4 x i32> %v, i32 %c, i32 2
  %idx = add i32 %i, 2
  %r = extractelement <4 x i32> %w, i32 %idx
  %sum = xor i32 %r, %mix
  store i32 %sum, ptr addrspace(1) %out
  ret void
}
