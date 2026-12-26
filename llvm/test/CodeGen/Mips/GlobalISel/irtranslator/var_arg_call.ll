; RUN: llc -O0 -mtriple=mipsel-linux-gnu -global-isel -stop-after=ir-translator %s -o - | FileCheck %s

; Whether a call is variadic comes from the function type of the call, also
; when the callee is not a known function. O32 passes the named
; floating-point arguments of a variadic call in GPRs, so the double goes in
; $r4 and $r5 both for the direct and for the indirect call.

declare void @vd(double, ...)

define void @direct_vararg(double %d) {
; CHECK-LABEL: name: direct_vararg
; CHECK-DAG:   $r4 = COPY
; CHECK-DAG:   $r5 = COPY
; CHECK-DAG:   $r6 = COPY
; CHECK:       JAL @vd, {{.*}}, implicit $r4, implicit $r5, implicit $r6
  call void (double, ...) @vd(double %d, i32 2)
  ret void
}

define void @indirect_vararg(ptr %fp, double %d) {
; CHECK-LABEL: name: indirect_vararg
; CHECK-DAG:   $r4 = COPY
; CHECK-DAG:   $r5 = COPY
; CHECK-DAG:   $r6 = COPY
; CHECK:       JALRPseudo {{.*}}, implicit $r4, implicit $r5, implicit $r6
  call void (double, ...) %fp(double %d, i32 2)
  ret void
}
