; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel -verify-machineinstrs %s -o - | FileCheck %s

; Even an agent fence can be restricted to local addresses. The ordinary
; local release wait alone does not cover a VMEM copy to LDS.
; CHECK-LABEL: peer:
; CHECK: buffer_load_dword {{.*}} lds
; CHECK: ds_write
; CHECK: s_waitcnt vmcnt(0)
; CHECK-NEXT: s_barrier
; CHECK: ds_read
@a = internal addrspace(3) global [128 x i32] poison, align 16
@b = internal addrspace(3) global [128 x i32] poison, align 16
define amdgpu_kernel void @peer(<4 x i32> %buf, ptr addrspace(1) %out) "amdgpu-flat-work-group-size"="128,128" {
  %i = call i32 @llvm.amdgcn.workitem.id.x()
  %off = shl i32 %i, 2
  %wave = call i32 @llvm.amdgcn.readfirstlane.i32(i32 %i)
  %dst = getelementptr i32, ptr addrspace(3) @a, i32 %wave
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %buf, ptr addrspace(3) %dst, i32 4, i32 %off, i32 0, i32 0, i32 0)
  %b = getelementptr i32, ptr addrspace(3) @b, i32 %i
  store i32 %i, ptr addrspace(3) %b
  fence syncscope("agent") release, !mmra !{!"amdgpu-synchronize-as", !"local"}
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("agent") acquire, !mmra !{!"amdgpu-synchronize-as", !"local"}
  %peer = xor i32 %i, 64
  %pa = getelementptr i32, ptr addrspace(3) @a, i32 %peer
  %pb = getelementptr i32, ptr addrspace(3) @b, i32 %peer
  %x = load i32, ptr addrspace(3) %pa
  %y = load i32, ptr addrspace(3) %pb
  %z = add i32 %x, %y
  %q = getelementptr i32, ptr addrspace(1) %out, i32 %i
  store i32 %z, ptr addrspace(1) %q
  ret void
}
