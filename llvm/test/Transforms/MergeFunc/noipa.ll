; RUN: opt -passes=mergefunc -S < %s | FileCheck %s

; MergeFunctions merging a `noipa` or `optnone` function with an identical one.
; If `noipa` (and `optnone` implying `noipa`) is working, MergeFunctions should
; NOT merge @foo_noipa/@baz_noipa or @foo_optnone/@baz_optnone, because it
; inspects the function definitions.

; CHECK-NOT: define internal i32 @foo(
define internal i32 @foo(i32 %x, i32 %y) noinline {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  ret i32 %sub
}

; CHECK: define internal i32 @baz(
define internal i32 @baz(i32 %x, i32 %y) noinline {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  ret i32 %sub
}

; CHECK: define internal i32 @foo_noipa(
define internal i32 @foo_noipa(i32 %x, i32 %y) noipa noinline {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  ret i32 %sub
}

; CHECK: define internal i32 @baz_noipa(
define internal i32 @baz_noipa(i32 %x, i32 %y) noipa noinline {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  ret i32 %sub
}

; CHECK: define internal i32 @foo_optnone(
define internal i32 @foo_optnone(i32 %x, i32 %y) optnone noinline {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  ret i32 %sub
}

; CHECK: define internal i32 @baz_optnone(
define internal i32 @baz_optnone(i32 %x, i32 %y) optnone noinline {
  %sum = add i32 %x, %y
  %mul = mul i32 %sum, %x
  %sub = sub i32 %mul, %y
  ret i32 %sub
}

define i32 @bar() {
  ; CHECK: call i32 @baz(
  %r1 = call i32 @foo(i32 1, i32 2)
  ; CHECK: call i32 @baz(
  %r2 = call i32 @baz(i32 3, i32 4)
  ; CHECK: call i32 @foo_noipa(
  %r3 = call i32 @foo_noipa(i32 1, i32 2)
  ; CHECK: call i32 @baz_noipa(
  %r4 = call i32 @baz_noipa(i32 3, i32 4)
  ; CHECK: call i32 @foo_optnone(
  %r5 = call i32 @foo_optnone(i32 1, i32 2)
  ; CHECK: call i32 @baz_optnone(
  %r6 = call i32 @baz_optnone(i32 3, i32 4)
  %res1 = add i32 %r1, %r2
  %res2 = add i32 %r3, %r4
  %res3 = add i32 %r5, %r6
  %res4 = add i32 %res1, %res2
  %res5 = add i32 %res4, %res3
  ret i32 %res5
}
