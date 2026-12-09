; RUN: llc -mtriple=amdgpu12.00-amd-amdhsa -verify-machineinstrs -amdgpu-s-branch-bits=6 %s -o - | FileCheck %s
; RUN: llc -mtriple=amdgpu12.00-amd-amdhsa -verify-machineinstrs -amdgpu-s-branch-bits=6 -amdgpu-long-branch-factor=0 %s -o - | FileCheck %s

; The first-wave flag is live across an indirect branch. Preserve it in
; a low bit of the aligned target until both adds have finished.
; CHECK: s_barrier_signal_isfirst
; CHECK: s_barrier_wait
; CHECK: s_getpc_b64
; CHECK: s_add_co_ci_u32 [[LO:s[0-9]+]], [[LO]],
; CHECK-NEXT: s_add_co_ci_u32
; CHECK-NEXT: s_wait_alu depctr_sa_sdst(0)
; CHECK-NEXT: s_bitcmp1_b32 [[LO]], 0
; CHECK-NEXT: s_bitset0_b32 [[LO]], 0
; CHECK-NEXT: s_wait_alu depctr_sa_sdst(0)
; CHECK-NEXT: s_setpc_b64
; CHECK: s_cselect_b32
define amdgpu_kernel void @branch(i32 %select, ptr %p1, ptr %p2, ptr addrspace(3) %dst, ptr addrspace(1) %out) {
  %take = icmp ne i32 %select, 0
  %lane = call i32 @llvm.amdgcn.workitem.id.x()
  %p = getelementptr i32, ptr addrspace(3) %dst, i32 %lane
  br i1 %take, label %left, label %right
left:
  %isfirst = call i1 @llvm.amdgcn.s.barrier.signal.isfirst(i32 -1)
  call void @llvm.amdgcn.s.barrier.wait(i16 -1)
  br label %end
right:
  %a = load i16, ptr %p1
  %b = load i16, ptr %p2
  %c = or i16 %a, %b
  store i16 %c, ptr addrspace(3) %p
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)
  call void @llvm.amdgcn.s.sleep(i32 0)

  %r = call i1 @llvm.amdgcn.s.barrier.signal.isfirst(i32 -1)
  call void @llvm.amdgcn.s.barrier.wait(i16 -1)
  call void @llvm.amdgcn.s.sleep(i32 2)
  br label %end
end:
  %k = phi i1 [%isfirst, %left], [%r, %right]
  %z = zext i1 %k to i32
  %q = getelementptr i32, ptr addrspace(1) %out, i32 %lane
  store i32 %z, ptr addrspace(1) %q
  ret void
}
