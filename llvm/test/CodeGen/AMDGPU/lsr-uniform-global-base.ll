; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu10.10-amd-amdhsa -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu11.51-amd-amdhsa -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.01-amd-amdhsa -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.01-amd-amdhsa -enable-new-pm -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.01-amd-amdhsa -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s
;
; LSR combines the uniform pointer IV with the lane-dependent offset.
; Recover the scalar base and keep the lane offset out of the recurrence.
;
; Adapted from the reproducer in issue #205524.

define amdgpu_kernel void @uniform_base(ptr addrspace(1) noalias readonly %in,
                                        ptr addrspace(1) noalias writeonly %out,
                                        i32 %K) {
; CHECK-LABEL: uniform_base:
; CHECK:       ; =>This Inner Loop Header:
; CHECK-NOT:     v_add
; CHECK:         global_load_{{[a-z0-9_]+}} {{v[0-9]+}}, {{v[0-9]+}}, s[{{[0-9]+}}:{{[0-9]+}}]
; CHECK-NOT:     v_add
; CHECK:         s_add_{{(co_)?u32|nc_u64}}
; CHECK-NOT:     v_add
; CHECK:         s_cbranch_scc
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %tid64 = zext nneg i32 %tid to i64
  %cond = icmp sgt i32 %K, 0
  br i1 %cond, label %loop.ph, label %exit

loop.ph:
  br label %loop

loop:
  %base = phi ptr addrspace(1) [ %in, %loop.ph ], [ %base.next, %loop ]
  %i = phi i32 [ 0, %loop.ph ], [ %i.next, %loop ]
  %acc = phi float [ 0.0, %loop.ph ], [ %acc.next, %loop ]
  %gep = getelementptr inbounds [2 x i8], ptr addrspace(1) %base, i64 %tid64
  %val16 = load half, ptr addrspace(1) %gep, align 2
  %val = fpext half %val16 to float
  %acc.next = fadd float %acc, %val
  %base.next = getelementptr inbounds i8, ptr addrspace(1) %base, i64 8
  %i.next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %i.next, %K
  br i1 %done, label %exit, label %loop

exit:
  %acc.exit = phi float [ 0.0, %entry ], [ %acc.next, %loop ]
  %out.gep = getelementptr inbounds [4 x i8], ptr addrspace(1) %out, i64 %tid64
  store float %acc.exit, ptr addrspace(1) %out.gep, align 4
  ret void
}
