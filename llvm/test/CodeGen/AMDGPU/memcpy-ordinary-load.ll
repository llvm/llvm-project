; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -O3 -o - %s | FileCheck %s

; The ordinary load is based on the memcpy source. The memcpy store should
; use only the destination's alias facts when the source cannot alias it.
; CHECK-LABEL: independent:
; CHECK: global_load_dword {{.*}}offset:16
; CHECK: global_store_dwordx4

; Without noalias on either input, %dst may equal %src + 16. The memcpy
; itself still has disjoint source and destination ranges in that case,
; but the ordinary load must see the memcpy store.
; CHECK-LABEL: maybe_alias:
; CHECK-NOT: global_load_dword {{.*}}offset:16
; CHECK: global_store_dwordx4
; CHECK: global_load_dword {{.*}}offset:16
; CHECK: global_store_dword {{.*}}

declare i32 @llvm.amdgcn.workitem.id.x()
declare void @llvm.memcpy.p1.p1.i64(ptr addrspace(1), ptr addrspace(1), i64, i1)

define amdgpu_kernel void @independent(ptr addrspace(1) noalias %dst,
                                       ptr addrspace(1) noalias readonly %src,
                                       ptr addrspace(1) noalias %out) {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %i = zext i32 %lane to i64
  %offset = shl i64 %i, 5
  %src.ptr = getelementptr i8, ptr addrspace(1) %src, i64 %offset
  %dst.ptr = getelementptr i8, ptr addrspace(1) %dst, i64 %offset
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %dst.ptr, ptr addrspace(1) align 16 %src.ptr, i64 16, i1 false)
  %probe.ptr = getelementptr i8, ptr addrspace(1) %src.ptr, i64 16
  %probe = load i32, ptr addrspace(1) %probe.ptr, align 4
  %out.ptr = getelementptr i32, ptr addrspace(1) %out, i64 %i
  store i32 %probe, ptr addrspace(1) %out.ptr, align 4
  ret void
}

define amdgpu_kernel void @maybe_alias(ptr addrspace(1) %dst,
                                       ptr addrspace(1) readonly %src,
                                       ptr addrspace(1) noalias %out) {
entry:
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %i = zext i32 %lane to i64
  %offset = shl i64 %i, 5
  %src.ptr = getelementptr i8, ptr addrspace(1) %src, i64 %offset
  %dst.ptr = getelementptr i8, ptr addrspace(1) %dst, i64 %offset
  call void @llvm.memcpy.p1.p1.i64(ptr addrspace(1) align 16 %dst.ptr, ptr addrspace(1) align 16 %src.ptr, i64 16, i1 false)
  %probe.ptr = getelementptr i8, ptr addrspace(1) %src.ptr, i64 16
  %probe = load i32, ptr addrspace(1) %probe.ptr, align 4
  %out.ptr = getelementptr i32, ptr addrspace(1) %out, i64 %i
  store i32 %probe, ptr addrspace(1) %out.ptr, align 4
  ret void
}
