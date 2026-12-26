; RUN: llc -mtriple=amdgpu12.60-amd-amdhsa < %s | FileCheck %s

; Check that amdgpu-no-early-exit-hint is forwarded to the
; .amdhsa_early_exit_hint_disable asm directive.

; CHECK-LABEL: {{^}}default:
; CHECK: .amdhsa_early_exit_hint_disable 0
define amdgpu_kernel void @default() {
  ret void
}

; CHECK-LABEL: {{^}}kern_amdgpu_no_early_exit_hint:
; CHECK: .amdhsa_early_exit_hint_disable 1
define amdgpu_kernel void @kern_amdgpu_no_early_exit_hint() #0 {
  ret void
}

; Not UB, the message is just a no-op
; CHECK-LABEL: {{^}}kern_amdgpu_no_early_exit_hint_calls_sendmsg:
; CHECK: .amdhsa_early_exit_hint_disable 1
define amdgpu_kernel void @kern_amdgpu_no_early_exit_hint_calls_sendmsg() #0 {
  call void @llvm.amdgcn.s.sendmsg(i32 10, i32 poison)
  ret void
}

attributes #0 = { "amdgpu-no-early-exit-hint" }
