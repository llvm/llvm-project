; RUN: llc -mtriple=amdgpu12.60-amd-amdhsa < %s | FileCheck %s

; Check that amdgpu-no-dispatch-ahead is forwarded to the
; .amdhsa_ asm directive.

; CHECK-LABEL: {{^}}default:
; CHECK: .amdhsa_dispatch_ahead 1
define amdgpu_kernel void @default() {
  ret void
}

; CHECK-LABEL: {{^}}kern_amdgpu_no_early_exit_hint:
; CHECK: .amdhsa_dispatch_ahead 0
define amdgpu_kernel void @kern_amdgpu_no_early_exit_hint() #0 {
  ret void
}

; Not UB, the message is just a no-op
; CHECK-LABEL: {{^}}kern_amdgpu_no_early_exit_hint_calls_sendmsg:
; CHECK: .amdhsa_dispatch_ahead 0
define amdgpu_kernel void @kern_amdgpu_no_early_exit_hint_calls_sendmsg() #0 {
  call void @llvm.amdgcn.s.wait.event(i16 4)
  ret void
}

attributes #0 = { "amdgpu-no-dispatch-ahead" }
