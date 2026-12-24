; RUN: opt -mtriple=amdgpu9.42-amd-amdhsa -passes=amdgpu-lower-kernel-arguments,memcpyopt -S %s -o %t
; RUN: FileCheck %s --check-prefix=IR < %t
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -O3 -verify-machineinstrs -o - %t | FileCheck %s --check-prefix=ASM

define amdgpu_kernel void @forward(ptr addrspace(1) noalias %tmp, ptr addrspace(1) noalias %src, ptr addrspace(1) noalias %dst) {
; IR-LABEL: define amdgpu_kernel void @forward(
; IR: call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %tmp.load, ptr addrspace(1) align 16 %src.load,
; IR-SAME: !amdgpu.operand.scopes
; IR: call void @llvm.mem{{cpy|move}}.p1.p1.i64(ptr addrspace(1) align 16 %dst.load, ptr addrspace(1) align 16 %src.load,
; IR-NOT: !amdgpu.operand.scopes
; IR: ret void
; ASM-LABEL: forward:
; ASM: global_load_dwordx4
; ASM: global_store_dwordx4
; ASM: global_store_dwordx4
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %tmp, ptr addrspace(1) align 16 %src, i64 16, i1 false)
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %dst, ptr addrspace(1) align 16 %tmp, i64 16, i1 false)
  ret void
}

define amdgpu_kernel void @fill(ptr addrspace(1) noalias %tmp, ptr addrspace(1) noalias %dst) {
; IR-LABEL: define amdgpu_kernel void @fill(
; IR: call void @llvm.memset.p1.i64(ptr addrspace(1) align 16 %tmp.load,
; IR: call void @llvm.memset.p1.i64(ptr addrspace(1) align 16 %dst.load,
; IR-NOT: !amdgpu.operand.scopes
; IR: ret void
; ASM-LABEL: fill:
; ASM-NOT: global_load
; ASM: global_store_dwordx4
; ASM-NOT: global_load
; ASM: global_store_dwordx4
  call void @llvm.memset.p1.i64(ptr addrspace(1) align 16 %tmp, i8 1, i64 16, i1 false)
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %dst, ptr addrspace(1) align 16 %tmp, i64 16, i1 false)
  ret void
}
