; @g is only found through its use in @n. Check that finding it does not count
; its IR size twice, which would exceed the size bound and stop inlining.
; RUN: opt -enable-ml-inliner=release -mlgo-model=_test_inc -passes=scc-oz-module-inliner -ml-advisor-size-increase-threshold=1.15 -S < %s | FileCheck %s

declare void @llvm.assume(i1)
declare void @ext(i32)

define void @n() noinline {
  call void @llvm.assume(i1 true) ["nonnull"(ptr @g)]
  ret void
}

define internal void @g() {
  call void @ext(i32 0)
  call void @ext(i32 1)
  call void @n()
  ret void
}

define void @small() {
  call void @ext(i32 8)
  call void @ext(i32 9)
  ret void
}

; CHECK-LABEL: define void @top(
; CHECK-NOT: call void @small
define void @top() {
  call void @small()
  call void @small()
  ret void
}
