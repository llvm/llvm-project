; Function passes grow @callee before it is inlined. Check that the IR size
; tracked by the advisor follows and does not become negative.
; RUN: opt -enable-ml-inliner=release -mlgo-model=_test_inc -passes=scc-oz-module-inliner -S < %s | FileCheck %s

; CHECK-LABEL: define {{.*}}i32 @caller(
; CHECK-NEXT:    ret i32 123
define i32 @caller() {
  %r = call i32 @callee(i64 0)
  ret i32 %r
}

define internal i32 @callee(i64 %i) {
  switch i64 %i, label %default [
    i64 3, label %return
    i64 10, label %return
  ]

default:
  ret i32 123

return:
  ret i32 0
}
