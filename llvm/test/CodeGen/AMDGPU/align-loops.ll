; RUN: llc -mtriple=amdgpu8.02 -align-loops=16 < %s | FileCheck -check-prefixes=CHECK,ALIGN16,GFX8-ALIGN16 %s
; RUN: llc -mtriple=amdgpu10.30 -align-loops=16 < %s | FileCheck -check-prefixes=CHECK,ALIGN16,GFX10-ALIGN16 %s
; RUN: llc -mtriple=amdgpu9.50 -align-loops=16 < %s | FileCheck -check-prefixes=CHECK,ALIGN16,GFX950-ALIGN16 %s
; RUN: llc -mtriple=amdgpu8.02 -align-loops=128 < %s | FileCheck -check-prefixes=CHECK,ALIGN128,GFX8-ALIGN128 %s
; RUN: llc -mtriple=amdgpu10.30 -align-loops=128 < %s | FileCheck -check-prefixes=CHECK,ALIGN128,GFX10-ALIGN128 %s
; RUN: llc -mtriple=amdgpu9.50 -align-loops=128 < %s | FileCheck -check-prefixes=CHECK,ALIGN128,GFX950-ALIGN128 %s
; RUN: llc -mtriple=amdgpu9.50 -align-loops=4 < %s | FileCheck -check-prefix=GFX950-ALIGN4 %s

; -align-loops replaces the default loop alignment. The subtarget specific
; loop alignment still applies on top of it, but does not lower it.

; CHECK-LABEL: small_loop:
; ALIGN16:       .p2align 4{{$}}
; ALIGN128:      .p2align 7{{$}}
; CHECK-NEXT:  .LBB0_1:
define amdgpu_kernel void @small_loop(ptr addrspace(1) %arg) {
bb:
  br label %bb2

bb1:
  ret void

bb2:
  %tmp1 = phi i32 [ 0, %bb ], [ %tmp2, %bb2 ]
  %tmp2 = add nuw nsw i32 %tmp1, 1
  %tmp3 = icmp eq i32 %tmp2, 1024
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  br i1 %tmp3, label %bb1, label %bb2
}

; A loop of this size is aligned to the cache line on GFX10.
; CHECK-LABEL: cache_line_loop:
; GFX8-ALIGN16:   .p2align 4{{$}}
; GFX10-ALIGN16:  .p2align 6{{$}}
; GFX950-ALIGN16: .p2align 4{{$}}
; ALIGN128:       .p2align 7{{$}}
; CHECK-NEXT:  .LBB1_1:
define amdgpu_kernel void @cache_line_loop(ptr addrspace(1) %arg) {
bb:
  br label %bb2

bb1:
  ret void

bb2:
  %tmp1 = phi i32 [ 0, %bb ], [ %tmp2, %bb2 ]
  %tmp2 = add nuw nsw i32 %tmp1, 1
  %tmp3 = icmp eq i32 %tmp2, 1024
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  tail call void @llvm.amdgcn.s.sleep(i32 0)
  br i1 %tmp3, label %bb1, label %bb2
}

; On GFX950 a block starting with an 8-byte instruction is aligned to the
; instruction fetch window, unless the requested alignment already keeps the
; instruction inside one.
; GFX950-ALIGN4-LABEL: fetch_window_loop:
; GFX950-ALIGN4:   .p2align 5, , 4
; GFX950-ALIGN4-NEXT: .LBB2_1: ; %body
; CHECK-LABEL: fetch_window_loop:
; GFX8-ALIGN16:    .p2align 4{{$}}
; GFX10-ALIGN16:   .p2align 4{{$}}
; GFX950-ALIGN16:  .p2align 4{{$}}
; GFX8-ALIGN128:   .p2align 7{{$}}
; GFX10-ALIGN128:  .p2align 7{{$}}
; GFX950-ALIGN128: .p2align 7{{$}}
; CHECK-NEXT:  .LBB2_1: ; %body
define amdgpu_kernel void @fetch_window_loop(ptr addrspace(1) %out, i32 %n, double %x) {
entry:
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %i.next, %body ]
  %acc = phi double [ %x, %entry ], [ %acc.next, %body ]
  %cmp = icmp slt i32 %i, %n
  br i1 %cmp, label %body, label %exit

body:
  %acc.next = fmul double %acc, %acc
  %i.next = add i32 %i, 1
  br label %header

exit:
  store double %acc, ptr addrspace(1) %out
  ret void
}
