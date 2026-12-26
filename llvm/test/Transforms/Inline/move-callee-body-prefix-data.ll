; RUN: opt -S -passes='cgscc(inline)' -inline-threshold=0 < %s | FileCheck %s

; The moved callee @y no longer references @z, so the call in @w is the last
; use of @z.

; CHECK-NOT: @z
; CHECK-NOT: @y

; CHECK-LABEL: define void @f() {
; CHECK-NEXT:    call void @ext()
; CHECK-NEXT:    ret void

; CHECK-LABEL: define void @w() {
; CHECK-NEXT:    call void @ext()
; CHECK-NEXT:    call void @ext()
; CHECK-NEXT:    ret void

declare void @ext()

define internal void @z() {
  call void @ext()
  call void @ext()
  ret void
}

define internal void @y() prefix ptr @z {
  call void @ext()
  ret void
}

define void @f() {
  call void @y()
  ret void
}

define void @w() {
  call void @z()
  ret void
}
