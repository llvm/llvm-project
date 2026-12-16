; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -verify-machineinstrs -amdgpu-s-branch-bits=6 %s -o - | FileCheck %s

; The reserved pair is free but the carry chain also writes SCC.
; CHECK: s_barrier_signal_isfirst
; CHECK: s_wait_kmcnt 0x0
; CHECK-NEXT: s_get_pc_i64
; CHECK: s_add_co_u32
; CHECK-NEXT: s_add_co_ci_u32
; CHECK: s_set_pc_i64
define amdgpu_kernel void @foo(i32 %c, ptr addrspace(1) %base) {
 %tid = call i32 @llvm.amdgcn.workitem.id.x()
 %index = zext i32 %tid to i64
 %out = getelementptr i32, ptr addrspace(1) %base, i64 %index
 %t = icmp eq i32 %c, 0
 br i1 %t, label %then, label %else
then:
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 store volatile i32 0, ptr addrspace(1) %out
 store volatile i32 1, ptr addrspace(1) %out
 call void @llvm.amdgcn.s.barrier.signal(i32 -1)
 br label %end
else:
 store volatile i32 42, ptr addrspace(1) %out
 %v = call i1 @llvm.amdgcn.s.barrier.signal.isfirst(i32 -1)
 br label %end
end:
 call void @llvm.amdgcn.s.barrier.wait(i16 -1)
 ret void
}
