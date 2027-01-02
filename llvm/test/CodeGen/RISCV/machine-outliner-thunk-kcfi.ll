; RUN: llc -mtriple=riscv64 -enable-machine-outliner -verify-machineinstrs -stop-after=machine-outliner -o - %s | FileCheck %s

define void @kcfi0(ptr noundef %callee, i1 %cond, ptr %p) nounwind minsize !kcfi_type !1 {
entry:
  call void %callee(i32 1, i32 2, i32 3, i32 4) [ "kcfi"(i32 12345678) ]
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

define void @kcfi1(ptr noundef %callee, i1 %cond, ptr %p) nounwind minsize !kcfi_type !1 {
entry:
  call void %callee(i32 1, i32 2, i32 3, i32 4) [ "kcfi"(i32 12345678) ]
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

define void @kcfi2(ptr noundef %callee, i1 %cond, ptr %p) nounwind minsize !kcfi_type !1 {
entry:
  call void %callee(i32 1, i32 2, i32 3, i32 4) [ "kcfi"(i32 12345678) ]
  br i1 %cond, label %left, label %right
left:
  store volatile i32 1, ptr %p
  ret void
right:
  store volatile i32 2, ptr %p
  ret void
}

!llvm.module.flags = !{!0}
!0 = !{i32 4, !"kcfi", i32 1}
!1 = !{i32 12345678}

; CHECK-LABEL: name: kcfi0
; CHECK: BUNDLE
; CHECK-NEXT: KCFI_CHECK
; CHECK-NEXT: PseudoCALLIndirect
; CHECK-LABEL: name: kcfi1
; CHECK: BUNDLE
; CHECK-NEXT: KCFI_CHECK
; CHECK-NEXT: PseudoCALLIndirect
; CHECK-LABEL: name: kcfi2
; CHECK: BUNDLE
; CHECK-NEXT: KCFI_CHECK
; CHECK-NEXT: PseudoCALLIndirect
