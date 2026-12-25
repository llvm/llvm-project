; RUN: opt -passes=ipsccp -S < %s | FileCheck %s

; IPSCCP must not propagate constant arguments into a `noclone` function.

; CHECK:      define internal i32 @foo(i32 %x)
; CHECK-NEXT:   ret i32 poison
define internal i32 @foo(i32 %x) noinline {
  ret i32 %x
}

; CHECK:      define internal i32 @foo_noclone(i32 %x)
; CHECK-NEXT:   ret i32 %x
define internal i32 @foo_noclone(i32 %x) noclone noinline {
  ret i32 %x
}

define i32 @bar() {
  %r = call i32 @foo(i32 42)
  %s = call i32 @foo_noclone(i32 42)
  ; CHECK: %res = add i32 42, %s
  %res = add i32 %r, %s
  ret i32 %res
}
