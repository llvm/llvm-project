; RUN: llc -mtriple=amdgpu12.60-amd-amdhsa -O0 < %s | FileCheck %s --check-prefixes=CHECK,SE
; RUN: llc -mtriple=amdgpu12.60-amd-amdhsa -mattr=-coherent-l2-within-device -O0 < %s | FileCheck %s --check-prefixes=CHECK,DEV
; RUN: llc -mtriple=amdgpu12.5-amd-amdhsa -mcpu=gfx12-5-generic -O0 < %s | FileCheck %s --check-prefixes=CHECK,DEV

define amdgpu_kernel void @agent_acquire() {
; CHECK-LABEL: agent_acquire:
; SE:           global_inv scope:SCOPE_SE
; DEV:          global_inv scope:SCOPE_DEV
; CHECK-NEXT:   s_wait_loadcnt 0x0
  fence syncscope("agent-one-as") acquire
  ret void
}

define amdgpu_kernel void @system_acquire() {
; CHECK-LABEL: system_acquire:
; CHECK:        global_inv scope:SCOPE_SYS
; CHECK-NEXT:   s_wait_loadcnt 0x0
  fence syncscope("one-as") acquire
  ret void
}
