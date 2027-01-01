; RUN: llc -mtriple=riscv64 -enable-machine-outliner -verify-machineinstrs < %s | FileCheck %s

; The module flag enables cf-protection-branch without requiring +zicfilp.

declare void @foo(i32, i32, i32, i32) nounwind willreturn
declare void @returns_twice(i32, i32, i32, i32) nounwind returns_twice

define void @protected0(i1 %cond, ptr %p) nounwind minsize {
entry:
  call void @foo(i32 1, i32 2, i32 3, i32 4)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

define void @protected1(i1 %cond, ptr %p) nounwind minsize {
entry:
  call void @foo(i32 1, i32 2, i32 3, i32 4)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

define void @protected2(i1 %cond, ptr %p) nounwind minsize {
entry:
  call void @foo(i32 1, i32 2, i32 3, i32 4)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

define void @protected_rt0(i1 %cond, ptr %p) nounwind minsize {
entry:
  call void @returns_twice(i32 1, i32 2, i32 3, i32 4)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

define void @protected_rt1(i1 %cond, ptr %p) nounwind minsize {
entry:
  call void @returns_twice(i32 1, i32 2, i32 3, i32 4)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

define void @protected_rt2(i1 %cond, ptr %p) nounwind minsize {
entry:
  call void @returns_twice(i32 1, i32 2, i32 3, i32 4)
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

!llvm.module.flags = !{!0, !1}
!0 = !{i32 8, !"cf-protection-branch", i32 1}
!1 = !{i32 1, !"cf-branch-label-scheme", !"unlabeled"}

; CHECK-LABEL: protected0:
; CHECK: lpad 0
; CHECK: call foo
; CHECK-LABEL: protected1:
; CHECK: lpad 0
; CHECK: call foo
; CHECK-LABEL: protected2:
; CHECK: lpad 0
; CHECK: call foo
; CHECK-LABEL: protected_rt0:
; CHECK: lpad 0
; CHECK: call returns_twice
; CHECK: lpad 0
; CHECK-LABEL: protected_rt1:
; CHECK: lpad 0
; CHECK: call returns_twice
; CHECK: lpad 0
; CHECK-LABEL: protected_rt2:
; CHECK: lpad 0
; CHECK: call returns_twice
; CHECK: lpad 0
; CHECK-NOT: tail foo
