; RUN: opt -S -mtriple=amdgpu11.00-amd-amdhsa -passes="lto<O1>" -o - %s | FileCheck %s
; RUN: opt -mtriple=amdgpu11.00-amd-amdhsa -passes="lto<O1>" %s | llc -global-isel=0 | FileCheck -check-prefixes=ASM,SDAG %s
; RUN: opt -mtriple=amdgpu11.00-amd-amdhsa -passes="lto<O1>" %s | llc -global-isel=1 | FileCheck -check-prefixes=ASM,GISEL %s

; REQUIRES: amdgpu-registered-target

@static = internal addrspace(3) global [64 x i32] poison, align 4
@static2 = internal addrspace(3) global [16 x i32] poison, align 4
@dynamic = external addrspace(3) global [0 x i32], align 4

; CHECK-LABEL: define internal i32 @callee(
; CHECK: load volatile i32, ptr addrspacecast (ptr addrspace(3) @llvm.amdgcn.kernel.dynlds to ptr)

; ASM-LABEL: callee:
; SDAG: v_dual_mov_b32 v0, 0x100
; GISEL: s_movk_i32 s0, 0x100
; GISEL: v_dual_mov_b32 v0, s0
; ASM: flat_load_b32 v0, v[0:1]
; ASM: s_setpc_b64
define internal i32 @callee(ptr %p) noinline {
  %v = load volatile i32, ptr %p, align 4
  ret i32 %v
}

define amdgpu_kernel void @kernel(ptr addrspace(1) %out) {
  store volatile i32 1, ptr addrspace(3) @static, align 4
  store volatile i32 2, ptr addrspace(3) @dynamic, align 4
  %v = call i32 @callee(ptr addrspacecast (ptr addrspace(3) @dynamic to ptr))
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: define internal i32 @shared_callee(
; CHECK: load volatile i32, ptr %p
define internal i32 @shared_callee(ptr %p) noinline {
  %v = load volatile i32, ptr %p, align 4
  ret i32 %v
}

; CHECK-LABEL: define amdgpu_kernel void @shared_kernel1(
; CHECK: call i32 @shared_callee(ptr addrspacecast (ptr addrspace(3) @llvm.amdgcn.shared_kernel1.dynlds to ptr))
define amdgpu_kernel void @shared_kernel1(ptr addrspace(1) %out) {
  store volatile i32 1, ptr addrspace(3) @static, align 4
  %v = call i32 @shared_callee(ptr addrspacecast (ptr addrspace(3) @dynamic to ptr))
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

; CHECK-LABEL: define amdgpu_kernel void @shared_kernel2(
; CHECK: call i32 @shared_callee(ptr addrspacecast (ptr addrspace(3) @llvm.amdgcn.shared_kernel2.dynlds to ptr))
define amdgpu_kernel void @shared_kernel2(ptr addrspace(1) %out) {
  store volatile i32 1, ptr addrspace(3) @static2, align 4
  %v = call i32 @shared_callee(ptr addrspacecast (ptr addrspace(3) @dynamic to ptr))
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
