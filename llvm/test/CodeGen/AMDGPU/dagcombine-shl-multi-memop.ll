; RUN: llc -global-isel=0 -mtriple=amdgpu12.50 < %s | FileCheck %s

; The shifted-pointer combine used to ask a MemSDNode for its address space
; without checking that the node had a unique memory operand. An LDS DMA
; transfer carries one operand for each side, so a shifted global pointer
; hit the assertion in getMemOperand() in either direction.

declare void @llvm.amdgcn.global.load.async.to.lds.b32(ptr addrspace(1), ptr addrspace(3), i32, i32)
declare void @llvm.amdgcn.global.store.async.from.lds.b32(ptr addrspace(1), ptr addrspace(3), i32, i32)

@lds = external addrspace(3) global [256 x i32], align 16

define amdgpu_kernel void @load_shifted_ptr(i64 %x) {
  ; CHECK-LABEL: load_shifted_ptr:
  ; CHECK: global_load_async_to_lds_b32
  %s = shl i64 %x, 2
  %p = inttoptr i64 %s to ptr addrspace(1)
  call void @llvm.amdgcn.global.load.async.to.lds.b32(ptr addrspace(1) %p, ptr addrspace(3) @lds, i32 0, i32 0)
  ret void
}

define amdgpu_kernel void @store_shifted_ptr(i64 %x) {
  ; CHECK-LABEL: store_shifted_ptr:
  ; CHECK: global_store_async_from_lds_b32
  %s = shl i64 %x, 2
  %p = inttoptr i64 %s to ptr addrspace(1)
  call void @llvm.amdgcn.global.store.async.from.lds.b32(ptr addrspace(1) %p, ptr addrspace(3) @lds, i32 0, i32 0)
  ret void
}
