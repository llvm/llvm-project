; RUN: opt -passes=attributor -S %s | FileCheck %s

; Check that the direct calls replacing the indirect calls in @dispatch keep
; the spir_func calling convention, with one and with two possible callees.
; The callbacks return i32, so the void calls cannot be promoted in place.

@g = global i32 0

define spir_func i32 @callback1() {
  store i32 1, ptr @g
  ret i32 1
}

define spir_func i32 @callback2() {
  store i32 2, ptr @g
  ret i32 2
}

define internal void @dispatch(ptr %fn1, ptr %fn2) {
; CHECK-LABEL: define internal void @dispatch(
; CHECK:         call spir_func void @callback1()
; CHECK:         call spir_func void @callback2()
; CHECK:         call spir_func void @callback1()
entry:
  call spir_func void %fn1()
  call spir_func void %fn2()
  ret void
}

define void @foo() {
entry:
  call void @dispatch(ptr @callback1, ptr @callback1)
  call void @dispatch(ptr @callback1, ptr @callback2)
  ret void
}
