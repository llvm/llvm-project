; RUN: llc -mtriple=amdgpu9.00-amd-amdhsa -verify-machineinstrs %s -o - | FileCheck %s

; Draining the FLAT load can leave no outstanding events when the
; paths diverge. The two copies must still get distinct LDS scopes.
; CHECK-LABEL: join:
; CHECK: flat_load_dword
; CHECK: s_waitcnt vmcnt(1) lgkmcnt(0)
; CHECK: s_waitcnt vmcnt(0)
; CHECK: v_readfirstlane
; CHECK: buffer_load_dword {{.*}}lds
; CHECK: buffer_load_dword {{.*}}lds
; CHECK: s_waitcnt vmcnt(0)
; CHECK-NEXT: ds_read_b32

@lds.0 = internal addrspace(3) global [64 x float] poison, align 16
@lds.1 = internal addrspace(3) global [64 x float] poison, align 16
declare void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32>, ptr addrspace(3) nocapture, i32, i32, i32, i32, i32)
declare void @llvm.amdgcn.sched.barrier(i32 immarg)
define amdgpu_kernel void @join(<4 x i32> inreg %rsrc, ptr addrspace(1) %out, ptr %generic, ptr addrspace(1) %other) {
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %flat = getelementptr i32, ptr %generic, i32 %tid
  %dst = getelementptr i32, ptr addrspace(1) %out, i32 %tid
  %tmp = getelementptr i32, ptr addrspace(1) %other, i32 %tid
  %addr = getelementptr i32, ptr addrspace(3) @lds.1, i32 %tid
  store i32 %tid, ptr addrspace(3) %addr, align 4
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %x = load i32, ptr %flat, align 4
  call void @llvm.amdgcn.sched.barrier(i32 0)
  store i32 %tid, ptr addrspace(1) %tmp, align 4
  call void @llvm.amdgcn.s.waitcnt(i32 113)
  call void @llvm.amdgcn.s.sleep(i32 1)
  call void @llvm.amdgcn.sched.barrier(i32 0)
  %cond = call i32 @llvm.amdgcn.readfirstlane(i32 %x)
  %c = icmp eq i32 %cond, 0
  br i1 %c, label %left, label %right
left:
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @lds.1, i32 4, i32 4, i32 0, i32 0, i32 0)
  br label %join
right:
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) @lds.0, i32 4, i32 12, i32 32, i32 0, i32 0)
  br label %join
join:
  %v = load i32, ptr addrspace(3) %addr, align 4
  store i32 %v, ptr addrspace(1) %dst, align 4
  ret void
}
