; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -global-isel=0 -verify-machineinstrs %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -global-isel=1 -verify-machineinstrs %s -o - | FileCheck %s

; The load dependency completes the discarded copy before the wait.
; Keep the younger copy pending until its own mark.
; CHECK-LABEL: completed_before_wait:
; CHECK: s_waitcnt vmcnt(1)
; CHECK: ; wait_asyncmark(17
; CHECK-NOT: s_waitcnt vmcnt(0)
; CHECK: ds_read_b32
; CHECK: ; wait_asyncmark(0
; CHECK: s_waitcnt vmcnt(0)
; CHECK: ds_read_b32
define amdgpu_kernel void @completed_before_wait(ptr addrspace(1) %in, ptr addrspace(3) %buf, ptr addrspace(1) %out, i1 %cond) #0 {
entry:
  %id = call i32 @llvm.amdgcn.workitem.id.x()
  %src = getelementptr i32, ptr addrspace(1) %in, i32 %id
  %p = getelementptr i32, ptr addrspace(3) %buf, i32 %id
  %other = getelementptr i32, ptr addrspace(3) %p, i32 2048
  %dest = getelementptr i32, ptr addrspace(1) %out, i32 %id
  %lds = getelementptr i32, ptr addrspace(3) %buf, i32 0
  %ptr0 = getelementptr i8, ptr addrspace(1) %src, i32 0
  %tile0 = getelementptr i8, ptr addrspace(3) %lds, i32 0
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %ptr0, ptr addrspace(3) %tile0, i32 4, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  %l = getelementptr i32, ptr addrspace(1) %src, i32 3072
  %acc = load i32, ptr addrspace(1) %l
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %t1 = getelementptr i32, ptr addrspace(3) %buf, i32 64
  %s1 = getelementptr i32, ptr addrspace(1) %src, i32 64
  call void @llvm.amdgcn.global.load.async.lds(ptr addrspace(1) %s1, ptr addrspace(3) %t1, i32 4, i32 0, i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 %id, ptr addrspace(3) %other
  br label %join
right:
  store volatile i32 9, ptr addrspace(3) %other
  br label %join
join:
  %sum = add i32 %acc, %id
  store volatile i32 %sum, ptr addrspace(3) %other
  call void @llvm.amdgcn.sched.barrier(i32 0)
  call void @llvm.amdgcn.asyncmark(i32 0)
  call void @llvm.amdgcn.wait.asyncmark(i16 17, i32 0)
  %x = load i32, ptr addrspace(3) %p
  call void @llvm.amdgcn.wait.asyncmark(i16 0, i32 0)
  %y = load volatile i32, ptr addrspace(3) %other
  %bp = getelementptr i32, ptr addrspace(3) %p, i32 64
  %b = load i32, ptr addrspace(3) %bp
  %w = add i32 %b, %y
  %z = add i32 %x, %w
  store i32 %z, ptr addrspace(1) %dest
  ret void
}
attributes #0 = { "amdgpu-flat-work-group-size"="64,64" }
