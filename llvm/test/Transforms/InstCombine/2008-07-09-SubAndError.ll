; RUN: opt < %s -passes=instcombine -S | FileCheck %s

; CHECK-NOT: sub i32 0

; PR2330

; CHECK-LABEL: define{{.*}} @foo(
; CHECK-NOT: sub i32 0
define i32 @foo(i32 %a) nounwind {
entry:
  %A = sub i32 5, %a
  %B = and i32 %A, 2
  ret i32 %B
}
