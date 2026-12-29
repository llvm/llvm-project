; RUN: llc -mtriple=amdgpu12.60-amd-amdhsa -O0 < %s | FileCheck %s --check-prefix=WAIT
; RUN: llc -mtriple=amdgpu12.60-amd-amdhsa -mattr=-global-inv-wb-waitcnts -O0 < %s | FileCheck %s --check-prefix=NO-WAIT
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -O0 < %s | FileCheck %s --check-prefixes=WAIT,GFX13
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -mattr=-global-inv-wb-waitcnts -O0 < %s | FileCheck %s --check-prefix=NO-WAIT

define amdgpu_kernel void @agent_acquire() {
; WAIT-LABEL: agent_acquire:
; WAIT:       global_inv
; GFX13-NEXT: s_wait_samplecnt 0x0
; WAIT-NEXT:  s_wait_loadcnt 0x0
; NO-WAIT-LABEL: agent_acquire:
; NO-WAIT:       global_inv
; NO-WAIT-NEXT:  s_endpgm
  fence syncscope("agent-one-as") acquire
  ret void
}

define amdgpu_kernel void @system_acquire() {
; WAIT-LABEL: system_acquire:
; WAIT:       global_inv scope:SCOPE_SYS
; GFX13-NEXT: s_wait_samplecnt 0x0
; WAIT-NEXT:  s_wait_loadcnt 0x0
; NO-WAIT-LABEL: system_acquire:
; NO-WAIT:       global_inv scope:SCOPE_SYS
; NO-WAIT-NEXT:  s_endpgm
  fence syncscope("one-as") acquire
  ret void
}

define amdgpu_kernel void @system_release() {
; WAIT-LABEL: system_release:
; WAIT:       s_wait_loadcnt 0x0
; WAIT-NEXT:  s_wait_storecnt 0x0
; WAIT-NEXT:  global_wb scope:SCOPE_SYS
; NO-WAIT-LABEL: system_release:
; NO-WAIT-NOT:   s_wait_loadcnt
; NO-WAIT-NOT:   s_wait_storecnt
; NO-WAIT:       global_wb scope:SCOPE_SYS
  fence syncscope("one-as") release
  ret void
}
