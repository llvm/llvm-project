; RUN: llc -mtriple=riscv32 -enable-machine-outliner -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=riscv64 -enable-machine-outliner -verify-machineinstrs < %s | FileCheck %s

; The synthetic argument list makes the repeated sequence large enough to
; outline if the profiling call is not explicitly excluded.
declare void @_mcount(i32, i32, i32, i32) nounwind

define void @profile0(i1 %cond, ptr %p) nounwind minsize {
entry:
  call void @_mcount(i32 1, i32 2, i32 3, i32 4)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

define void @profile1(i1 %cond, ptr %p) nounwind minsize {
entry:
  call void @_mcount(i32 1, i32 2, i32 3, i32 4)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

define void @profile2(i1 %cond, ptr %p) nounwind minsize {
entry:
  call void @_mcount(i32 1, i32 2, i32 3, i32 4)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

; CHECK-LABEL: profile0:
; CHECK: call _mcount
; CHECK-LABEL: profile1:
; CHECK: call _mcount
; CHECK-LABEL: profile2:
; CHECK: call _mcount
