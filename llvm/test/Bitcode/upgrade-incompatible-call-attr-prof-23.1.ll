; RUN: llvm-dis -o - %s.bc | FileCheck %s
; RUN: opt -passes=verify -disable-output %s.bc

declare void @f(i32)

declare i32 @personality(...)

; CHECK-LABEL: define void @plain(
; CHECK: call void @f(i32 0)
define void @plain() {
  call void @f(i32 nofree 0)
  ret void
}

; CHECK-LABEL: define void @value_profile(
; CHECK: call void @f(i32 0), !prof
define void @value_profile() {
  call void @f(i32 nofree 0), !prof !0
  ret void
}

; CHECK-LABEL: define void @invoke_branch_weights(
; CHECK: invoke void @f(i32 0)
define void @invoke_branch_weights() personality ptr @personality {
  invoke void @f(i32 nofree 0)
          to label %cont unwind label %lpad, !prof !1

cont:
  ret void

lpad:
  %lp = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %lp
}

!0 = !{!"VP", i32 0, i64 100, i64 1234, i64 100}
!1 = !{!"branch_weights", i32 10, i32 1}
