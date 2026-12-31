; RUN: opt < %s -passes=instcombine -S | FileCheck %s
; PR4366

; CHECK-LABEL: define{{.*}} @a(
; CHECK: store i32 0,
define void @a() {
  store i32 0, ptr addrspace(1) null
  ret void
}
