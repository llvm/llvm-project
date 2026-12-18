; RUN: llc -mtriple=amdgpu12.00-amd-amdhsa -global-isel=0 -O3 < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.00-amd-amdhsa -global-isel=1 -global-isel-abort=1 -O3 < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -global-isel=0 -O3 < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu12.50-amd-amdhsa -global-isel=1 -global-isel-abort=1 -O3 < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -global-isel=0 -O3 < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu13.10-amd-amdhsa -global-isel=1 -global-isel-abort=1 -O3 < %s | FileCheck %s

; The release fence must drain the LDS store from the previous iteration.
; FIXME: Leave no outstanding LDS stores when signaling the barrier.
define amdgpu_kernel void @loop_carried_soft_dscnt(ptr addrspace(3) %lds, i32 %n) #0 {
; CHECK-LABEL: loop_carried_soft_dscnt:
; CHECK:       ; %loop
; CHECK:       s_wait_dscnt 0x1
; CHECK-NEXT:  s_barrier_signal -1
; CHECK:       ds_store_b32
; CHECK:       s_cbranch
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %own = getelementptr i32, ptr addrspace(3) %lds, i32 %tid
  %peer = xor i32 %tid, 64
  %other = getelementptr i32, ptr addrspace(3) %lds, i32 %peer
  store i32 0, ptr addrspace(3) %own
  call void @llvm.amdgcn.s.wait.dscnt(i16 0)
  call void @llvm.amdgcn.s.barrier()
  br label %loop

loop:
  %i = phi i32 [0, %entry], [%next, %loop]
  call void @llvm.amdgcn.s.wait.dscnt(i16 1)
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %v = load volatile i32, ptr addrspace(3) %other
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  store i32 %i, ptr addrspace(3) %own
  %next = add i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

attributes #0 = { "amdgpu-flat-work-group-size"="256,256" }
