; RUN: llc -mtriple=amdgpu8.02 < %s | FileCheck -check-prefixes=CHECK,GFX8 %s
; RUN: llc -mtriple=amdgpu10.30 < %s | FileCheck -check-prefixes=CHECK,GFX10 %s
; RUN: llc -mtriple=amdgpu9.50 < %s | FileCheck -check-prefixes=CHECK,GFX950 %s

; The "align-loops" attribute replaces the default loop alignment. The
; subtarget specific loop alignment still applies on top of it.

; CHECK-LABEL: small_loop:
; CHECK:         .p2align 4{{$}}
; CHECK-NEXT:  .LBB0_1:
define amdgpu_kernel void @small_loop(ptr addrspace(1) %arg) "align-loops"="16" {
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
; GFX8:          .p2align 4{{$}}
; GFX10:         .p2align 6{{$}}
; GFX950:        .p2align 4{{$}}
; CHECK-NEXT:  .LBB1_1:
define amdgpu_kernel void @cache_line_loop(ptr addrspace(1) %arg) "align-loops"="16" {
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
; CHECK-LABEL: fetch_window_loop:
; CHECK:         .p2align 4{{$}}
; CHECK-NEXT:  .LBB2_1: ; %body
define amdgpu_kernel void @fetch_window_loop(ptr addrspace(1) %out, i32 %n, double %x) "align-loops"="16" {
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

; A larger "align-loops" value is not lowered to the cache line alignment.
; CHECK-LABEL: cache_line_loop_align128:
; CHECK:         .p2align 7{{$}}
; CHECK-NEXT:  .LBB3_1:
define amdgpu_kernel void @cache_line_loop_align128(ptr addrspace(1) %arg) "align-loops"="128" {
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

; A larger "align-loops" value is not lowered to the fetch window alignment.
; CHECK-LABEL: fetch_window_loop_align128:
; CHECK:         .p2align 7{{$}}
; CHECK-NEXT:  .LBB4_1: ; %body
define amdgpu_kernel void @fetch_window_loop_align128(ptr addrspace(1) %out, i32 %n, double %x) "align-loops"="128" {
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

; A requested alignment smaller than the instruction does not prevent the fetch
; window alignment.
; CHECK-LABEL: fetch_window_loop_align4:
; GFX950:        .p2align 5, , 4
; GFX950-NEXT: .LBB5_1: ; %body
define amdgpu_kernel void @fetch_window_loop_align4(ptr addrspace(1) %out, i32 %n, double %x) "align-loops"="4" {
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
