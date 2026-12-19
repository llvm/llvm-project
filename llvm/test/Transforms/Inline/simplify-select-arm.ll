; RUN: opt < %s -passes='inline,dce' -inline-threshold=0 -S | FileCheck %s

declare void @side_effect()

define i32 @callee(i1 %cond, i32 %x, i32 %y) {
  %true = xor i32 %x, 10
  %false = xor i32 %y, 11
  %tag = select i1 %cond, i32 %true, i32 %false
  switch i32 %tag, label %slow [
    i32 6, label %fast
  ]

fast:
  ret i32 42

slow:
  call void @side_effect()
  call void @side_effect()
  ret i32 0
}

define i32 @select_true(i32 %y) {
; CHECK-LABEL: @select_true(
; CHECK-NEXT:    ret i32 42
  %result = call i32 @callee(i1 true, i32 12, i32 %y)
  ret i32 %result
}

define i32 @select_false(i32 %x) {
; CHECK-LABEL: @select_false(
; CHECK-NEXT:    ret i32 42
  %result = call i32 @callee(i1 false, i32 %x, i32 13)
  ret i32 %result
}

define i32 @select_unknown_arm(i32 %x) {
; CHECK-LABEL: @select_unknown_arm(
; CHECK-NEXT:    %result = call i32 @callee(i1 true, i32 %x, i32 13)
; CHECK-NEXT:    ret i32 %result
  %result = call i32 @callee(i1 true, i32 %x, i32 13)
  ret i32 %result
}
