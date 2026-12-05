; RUN: opt -passes=argpromotion -S < %s | FileCheck %s

; Argument promotion must not rewrite the signature of a `noclone` function.

; CHECK-LABEL: define internal i32 @callee(i32 {{%.*}})
define internal i32 @callee(ptr %p) {
  %v = load i32, ptr %p
  ret i32 %v
}

; CHECK-LABEL: define internal i32 @callee_noclone(ptr %p)
define internal i32 @callee_noclone(ptr %p) noclone {
  %v = load i32, ptr %p
  ret i32 %v
}

; CHECK-LABEL: define i32 @caller(
; CHECK:         call i32 @callee(i32 {{%.*}})
; CHECK:         call i32 @callee_noclone(ptr %p)
define i32 @caller(ptr %p) {
  %a = call i32 @callee(ptr %p)
  %b = call i32 @callee_noclone(ptr %p)
  %r = add i32 %a, %b
  ret i32 %r
}
