; RUN: opt -passes='ipsccp<func-spec>' -force-specialization -S < %s | FileCheck %s

; Function specialization must not create specialized copies of a `noclone`
; function.

define i32 @foo(i32 %x, i32 %y) {
  %r = add i32 %x, %y
  ret i32 %r
}

define i32 @foo_noclone(i32 %x, i32 %y) noclone {
  %r = add i32 %x, %y
  ret i32 %r
}

; CHECK:      call i32 @foo.specialized.1(
; CHECK:      call i32 @foo_noclone(
; CHECK:      define internal i32 @foo.specialized.1(
; CHECK-NOT:  @foo_noclone.specialized
define i32 @test() {
  %r = call i32 @foo(i32 0, i32 5)
  %s = call i32 @foo_noclone(i32 0, i32 5)
  %res = add i32 %r, %s
  ret i32 %res
}
