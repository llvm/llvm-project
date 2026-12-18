; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel=0 -O3 < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.42-amd-amdhsa -global-isel=1 -global-isel-abort=1 -O3 < %s | FileCheck %s

; FIXME: Move the wait for the direct load on the backedge before the barrier.
; The direct load on the backedge must finish before the other wave reads LDS.
define amdgpu_kernel void @dma_loop(<4 x i32> inreg %rsrc, ptr addrspace(3) %dst, i32 %n) #0 {
; CHECK-LABEL: dma_loop:
; CHECK:       ; %loop
; CHECK:       s_waitcnt lgkmcnt(0)
; CHECK-NEXT:  s_barrier
; CHECK-NEXT:  s_waitcnt vmcnt(0)
; CHECK-NEXT:  ds_read_b32
; CHECK:       buffer_load_dword {{.*}} lds
; CHECK:       s_cbranch
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %off = shl i32 %tid, 2
  %base = call i32 @llvm.amdgcn.readfirstlane(i32 %tid)
  %wave = getelementptr i32, ptr addrspace(3) %dst, i32 %base
  %peer = xor i32 %tid, 64
  %other = getelementptr i32, ptr addrspace(3) %dst, i32 %peer
  store i32 0, ptr addrspace(3) %other
  br label %loop

loop:
  %i = phi i32 [0, %entry], [%next, %loop]
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %v = load volatile i32, ptr addrspace(3) %other
  fence syncscope("workgroup") release
  call void @llvm.amdgcn.s.barrier()
  fence syncscope("workgroup") acquire
  %soff = shl i32 %i, 10
  call void @llvm.amdgcn.raw.buffer.load.lds(<4 x i32> %rsrc, ptr addrspace(3) %wave, i32 4, i32 %off, i32 %soff, i32 0, i32 0)
  %next = add i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
attributes #0 = { "amdgpu-flat-work-group-size"="256,256" }
