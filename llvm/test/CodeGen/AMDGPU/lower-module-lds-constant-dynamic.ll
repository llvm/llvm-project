; RUN: llc -mtriple=amdgpu11.00-amd-amdhsa < %s | FileCheck %s

@const = internal addrspace(3) constant [16 x i32] poison, align 4
@dynamic = external addrspace(3) global [0 x i32], align 4

; CHECK-LABEL: kernel:
; CHECK: .amdhsa_group_segment_fixed_size 64
define amdgpu_kernel void @kernel(ptr addrspace(1) %out) {
  store volatile i32 123, ptr addrspace(3) @dynamic, align 4
  store ptr addrspace(3) @const, ptr addrspace(1) %out, align 4
  ret void
}
