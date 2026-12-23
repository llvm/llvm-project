; RUN: opt -passes=inline -S < %s | FileCheck %s

; Ensure that when an inlined call simplifies to a pre-existing call in the
; caller (updating VMap via RAUW), memprof metadata propagation does not
; corrupt or strip !memprof / !callsite metadata on the caller's call.

declare ptr @malloc(i64)
declare ptr @llvm.ptrmask.p0.i64(ptr, i64)
declare i64 @ext_call()
declare i64 @llvm.umax.i64(i64, i64)
declare void @other()

define ptr @callee_ptr_no_md(ptr %p) {
  %r = call ptr @llvm.ptrmask.p0.i64(ptr %p, i64 -1)
  ret ptr %r
}

define i64 @callee_int_no_md(i64 %x) {
  %r = call i64 @llvm.umax.i64(i64 %x, i64 0)
  ret i64 %r
}

define ptr @callee_ptr_with_md(ptr %p) {
  call void @other(), !callsite !7
  %r = call ptr @llvm.ptrmask.p0.i64(ptr %p, i64 -1)
  ret ptr %r
}

; CHECK-LABEL: define ptr @caller_ptr_no_callee_md()
; CHECK:         %a = call ptr @malloc(i64 8), !memprof ![[MEMPROF:[0-9]+]], !callsite ![[CS1:[0-9]+]]
; CHECK-NEXT:    ret ptr %a
define ptr @caller_ptr_no_callee_md() {
  %a = call ptr @malloc(i64 8), !memprof !0, !callsite !5
  %b = call ptr @callee_ptr_no_md(ptr %a), !callsite !6
  ret ptr %b
}

; CHECK-LABEL: define i64 @caller_int_no_callee_md()
; CHECK:         %a = call i64 @ext_call(), !callsite ![[CS1]]
; CHECK-NEXT:    ret i64 %a
define i64 @caller_int_no_callee_md() {
  %a = call i64 @ext_call(), !callsite !5
  %b = call i64 @callee_int_no_md(i64 %a), !callsite !6
  ret i64 %b
}

; CHECK-LABEL: define ptr @caller_ptr_with_callee_md_unprofiled_cs()
; CHECK:         %a = call ptr @malloc(i64 8), !memprof ![[MEMPROF]], !callsite ![[CS1]]
; CHECK-NEXT:    call void @other(){{$}}
; CHECK-NEXT:    ret ptr %a
define ptr @caller_ptr_with_callee_md_unprofiled_cs() {
  %a = call ptr @malloc(i64 8), !memprof !0, !callsite !5
  %b = call ptr @callee_ptr_with_md(ptr %a)
  ret ptr %b
}

; CHECK-LABEL: define ptr @caller_ptr_with_callee_md_profiled_cs()
; CHECK:         %a = call ptr @malloc(i64 8), !memprof ![[MEMPROF]], !callsite ![[CS1]]
; CHECK-NEXT:    call void @other(), !callsite ![[CS32:[0-9]+]]
; CHECK-NEXT:    ret ptr %a
define ptr @caller_ptr_with_callee_md_profiled_cs() {
  %a = call ptr @malloc(i64 8), !memprof !0, !callsite !5
  %b = call ptr @callee_ptr_with_md(ptr %a), !callsite !6
  ret ptr %b
}

; CHECK: ![[MEMPROF]] = !{![[MIB1:[0-9]+]], ![[MIB2:[0-9]+]]}
; CHECK: ![[MIB1]] = !{![[STACK1:[0-9]+]], !"notcold"}
; CHECK: ![[STACK1]] = !{i64 1, i64 99}
; CHECK: ![[MIB2]] = !{![[STACK2:[0-9]+]], !"cold"}
; CHECK: ![[STACK2]] = !{i64 1, i64 88}
; CHECK: ![[CS1]] = !{i64 1}
; CHECK: ![[CS32]] = !{i64 3, i64 2}

!0 = !{!1, !3}
!1 = !{!2, !"notcold"}
!2 = !{i64 1, i64 99}
!3 = !{!4, !"cold"}
!4 = !{i64 1, i64 88}
!5 = !{i64 1}
!6 = !{i64 2}
!7 = !{i64 3}
