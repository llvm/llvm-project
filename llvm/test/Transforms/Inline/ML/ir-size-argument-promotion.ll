; ArgumentPromotion adds loads to @caller before the inliner visits it. Check
; that they count towards the size bound, which leaves room for one inlining.
; RUN: opt -enable-ml-inliner=release -mlgo-model=_test_inc -passes='default<O3>' -ml-advisor-size-increase-threshold=1.15 -S < %s | FileCheck %s

; CHECK-LABEL: define {{.*}}void @caller(
; CHECK-COUNT-1: call void @small
; CHECK-NOT: call void @small
define void @caller(ptr dereferenceable(4) align 4 %p) {
  %a = call i32 @callee(ptr %p)
  call void @use(i32 %a)
  %b = call i32 @callee(ptr %p)
  call void @use(i32 %b)
  %c = call i32 @callee(ptr %p)
  call void @use(i32 %c)
  call void @small()
  call void @small()
  ret void
}

define internal i32 @callee(ptr %q) noinline {
  %v = load i32, ptr %q
  ret i32 %v
}

define void @small() {
  call void @use(i32 1)
  call void @use(i32 2)
  ret void
}

declare void @use(i32)
