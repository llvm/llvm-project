; RUN: llc -mtriple=amdgpu11.00 -verify-machineinstrs %s -o - | FileCheck --check-prefixes=GCN,GFX11 %s
; RUN: llc -mtriple=amdgpu12.01 -verify-machineinstrs %s -o - | FileCheck --check-prefixes=GCN,GFX12 %s

; Loads to opposite halves from different pipelines can race.
; GCN-LABEL: global_then_local:
; GCN: global_load_d16_b16 v0,
; GFX11: s_waitcnt vmcnt(0)
; GFX12: s_wait_loadcnt 0
; GCN: ds_load_u16_d16_hi v0,
define half @global_then_local(ptr addrspace(1) %g, ptr addrspace(3) %l) {
  %a = load half, ptr addrspace(1) %g
  %b = load half, ptr addrspace(3) %l
  %c = fadd half %a, %b
  ret half %c
}

; Ordered global loads need no intermediate wait.
; GCN-LABEL: two_globals:
; GCN: global_load_d16_b16 v0,
; GCN-NEXT: global_load_d16_hi_b16 v0,
define i16 @two_globals(ptr addrspace(1) %p, ptr addrspace(1) %q) {
  %lo = load i16, ptr addrspace(1) %p
  %hi = load i16, ptr addrspace(1) %q
  %sum = or i16 %lo, %hi
  ret i16 %sum
}
