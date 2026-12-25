; RUN: opt -passes=deadargelim -S < %s | FileCheck %s

; Dead argument elimination must not rewrite the signature of a `noclone`
; function.

; CHECK-LABEL: define internal void @callee()
define internal void @callee(i32 %unused) {
  ret void
}

; CHECK-LABEL: define internal void @callee_noclone(i32 %unused)
define internal void @callee_noclone(i32 %unused) noclone {
  ret void
}

; CHECK-LABEL: define void @caller()
; CHECK:         call void @callee()
; CHECK:         call void @callee_noclone(i32 1)
define void @caller() {
  call void @callee(i32 1)
  call void @callee_noclone(i32 1)
  ret void
}
