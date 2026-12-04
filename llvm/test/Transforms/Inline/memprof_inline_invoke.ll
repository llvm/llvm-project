; RUN: opt -passes=inline -S %s | FileCheck %s

; Memprof and callsite metadata on an inlined invoke is removed when the
; inlined call has no callsite metadata, as it is for an inlined call.

declare ptr @_Znwm(i64)
declare i32 @__gxx_personality_v0(...)

define ptr @invoke_callee() personality ptr @__gxx_personality_v0 {
entry:
  %p = invoke ptr @_Znwm(i64 8)
          to label %cont unwind label %lpad, !memprof !0, !callsite !5

cont:
  ret ptr %p

lpad:
  %lp = landingpad { ptr, i32 }
          cleanup
  resume { ptr, i32 } %lp
}

define ptr @call_callee() {
  %p = call ptr @_Znwm(i64 8), !memprof !0, !callsite !5
  ret ptr %p
}

; CHECK-LABEL: define ptr @invoke_not_profiled()
; CHECK:         invoke ptr @_Znwm(i64 8)
; CHECK-NEXT:      to label %invoke_callee.exit unwind label %lpad.i{{$}}
define ptr @invoke_not_profiled() personality ptr @__gxx_personality_v0 {
  %p = call ptr @invoke_callee()
  ret ptr %p
}

; CHECK-LABEL: define ptr @call_not_profiled()
; CHECK:         call ptr @_Znwm(i64 8){{$}}
define ptr @call_not_profiled() {
  %p = call ptr @call_callee()
  ret ptr %p
}

; The metadata is kept when the inlined call has callsite metadata.
; CHECK-LABEL: define ptr @invoke_profiled()
; CHECK:         invoke ptr @_Znwm(i64 8)
; CHECK-NEXT:      to label %invoke_callee.exit unwind label %lpad.i, !memprof ![[MEMPROF:[0-9]+]], !callsite ![[CALLSITE:[0-9]+]]
define ptr @invoke_profiled() personality ptr @__gxx_personality_v0 {
  %p = call ptr @invoke_callee(), !callsite !6
  ret ptr %p
}

; CHECK: ![[MEMPROF]] = !{![[MIB1:[0-9]+]], ![[MIB2:[0-9]+]]}
; CHECK: ![[MIB1]] = !{![[STACK1:[0-9]+]], !"notcold"}
; CHECK: ![[STACK1]] = !{i64 1, i64 2, i64 3}
; CHECK: ![[MIB2]] = !{![[STACK2:[0-9]+]], !"cold"}
; CHECK: ![[STACK2]] = !{i64 1, i64 2, i64 4}
; CHECK: ![[CALLSITE]] = !{i64 1, i64 2}

!0 = !{!1, !3}
!1 = !{!2, !"notcold"}
!2 = !{i64 1, i64 2, i64 3}
!3 = !{!4, !"cold"}
!4 = !{i64 1, i64 2, i64 4}
!5 = !{i64 1}
!6 = !{i64 2}
