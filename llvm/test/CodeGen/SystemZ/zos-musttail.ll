; Test that musttail calls are lowered as tail calls on XPLINK64. The argument
; area is part of the frame of the caller and is reused for the arguments of the
; callee. The frame of the caller is then destroyed before branching.
;
; RUN: llc < %s -mtriple=s390x-ibm-zos -verify-machineinstrs | \
; RUN:   FileCheck %s --check-prefixes=CHECK,OPT
; RUN: llc < %s -mtriple=s390x-ibm-zos -verify-machineinstrs -O0 | FileCheck %s

declare i64 @ext2(i64, i64)
declare i64 @ext6(i64, i64, i64, i64, i64, i64)
declare i64 @vararg_callee(ptr, i64, ...)
declare i64 @other(i64)

define internal i64 @int6(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f) {
  ret i64 %f
}

define internal i64 @int_plain(i64 %a) {
  ret i64 %a
}

define internal i64 @int_musttail(i64 %a, i64 %b) {
  %r = musttail call i64 @ext2(i64 %a, i64 %b)
  ret i64 %r
}

; Register arguments only.
define i64 @reg_args(i64 %a, i64 %b) {
; CHECK-LABEL: reg_args DS 0H
; CHECK:      lg 7,2072(4)
; CHECK-NEXT: aghi 4,{{[0-9]+}}
; CHECK-NEXT: br 6
  %r = musttail call i64 @ext2(i64 %b, i64 %a)
  ret i64 %r
}

; An indirect call is made through R6.
define i64 @indirect(i64 %a, ptr %f) {
; CHECK-LABEL: indirect DS 0H
; CHECK:      lg 7,2072(4)
; CHECK-NEXT: aghi 4,{{[0-9]+}}
; CHECK-NEXT: br 6
  %r = musttail call i64 %f(i64 %a, ptr %f)
  ret i64 %r
}

; The arguments on the stack are exchanged in the incoming argument area. The
; two stores must not be scheduled before the loads.
define i64 @stack_args(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f) {
; CHECK-LABEL: stack_args DS 0H
; CHECK-DAG:  lg {{[0-9]+}},2336(4)
; CHECK-DAG:  lg {{[0-9]+}},2344(4)
; CHECK-NOT:  br
; CHECK-DAG:  stg {{[0-9]+}},2336(4)
; CHECK-DAG:  stg {{[0-9]+}},2344(4)
; CHECK:      {{lg|lmg}} 7,{{.*}}2072(4)
; CHECK:      aghi 4,{{[0-9]+}}
; CHECK-NEXT: br 6
  %r = musttail call i64 @ext6(i64 %a, i64 %b, i64 %c, i64 %d, i64 %f, i64 %e)
  ret i64 %r
}

; The entry point of the callee is passed in R6, even if it is in the same
; module. The callee finds its entry point from the call site of its caller,
; which is the call site of the replaced function, and so must be of type BASR.
define i64 @internal_callee(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f) {
; CHECK-LABEL: internal_callee DS 0H
; CHECK:      lg 6,{{[0-9]+}}({{[0-9]+}})
; CHECK:      {{lg|lmg}} 7,{{.*}}2072(4)
; CHECK-NEXT: aghi 4,{{[0-9]+}}
; CHECK-NEXT: br 6
  %r = musttail call i64 @int6(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e, i64 %f)
  ret i64 %r
}

; A function that continues with a musttail call is called with BASR, while a
; function in the same module that does not is called with BRASL.
define i64 @call_internal(i64 %a, i64 %b) {
; CHECK-LABEL: call_internal DS 0H
; CHECK:      brasl 7,int_plain
; CHECK:      basr 7,6
  %x = call i64 @int_plain(i64 %a)
  %y = call i64 @int_musttail(i64 %x, i64 %b)
  ret i64 %y
}

; The variable argument registers are saved in the prologue. They are reloaded
; from there, as they were clobbered by the call.
define i64 @vararg_clobbered(ptr %p, i64 %x, ...) {
; CHECK-LABEL: vararg_clobbered DS 0H
; CHECK:      stg 3,[[SLOT:[0-9]+]](4)
; CHECK:      basr 7,6
; CHECK:      lg {{[0-9]+}},[[SLOT]](4)
; CHECK:      {{lg|lmg}} 7,{{.*}}2072(4)
; CHECK:      br 6
  %c = call i64 @other(i64 %x)
  %r = musttail call i64 (ptr, i64, ...) @vararg_callee(ptr %p, i64 %c, ...)
  ret i64 %r
}

; Narrow arguments in the stack are right-justified in their 8-byte slots. The
; slots of the two i32 arguments are exchanged, the float arguments in
; registers are exchanged too. The frame is larger at -O0, so the offsets are
; only checked with optimization.
declare i64 @ext_narrow(i32, i64, i64, i32 signext, float, double, i32 signext, float)
define i64 @narrow_stack_args(i32 %a, i64 %b, i64 %c, i32 signext %d, float %e, double %g, i32 signext %h, float %i) {
; CHECK-LABEL: narrow_stack_args DS 0H
; OPT-DAG:    lgf {{[0-9]+}},2332(4)
; OPT-DAG:    lgf {{[0-9]+}},2356(4)
; OPT-NOT:    br
; OPT-DAG:    stg {{[0-9]+}},2328(4)
; OPT-DAG:    stg {{[0-9]+}},2352(4)
; CHECK:      aghi 4,{{[0-9]+}}
; CHECK-NEXT: br 6
  %r = musttail call i64 @ext_narrow(i32 %a, i64 %b, i64 %c, i32 signext %h, float %i, double %g, i32 signext %d, float %e)
  ret i64 %r
}

; The sret pointer is passed in a register, the stack arguments are exchanged.
declare void @ext_sret(ptr sret(i64), i64, i64, i64, i64)
define void @sret_args(ptr sret(i64) %p, i64 %a, i64 %b, i64 %c, i64 %d) {
; CHECK-LABEL: sret_args DS 0H
; OPT-DAG:    lg {{[0-9]+}},2328(4)
; OPT-DAG:    lg {{[0-9]+}},2336(4)
; OPT-NOT:    br
; OPT-DAG:    stg {{[0-9]+}},2328(4)
; OPT-DAG:    stg {{[0-9]+}},2336(4)
; CHECK:      aghi 4,{{[0-9]+}}
; CHECK-NEXT: br 6
  musttail call void @ext_sret(ptr sret(i64) %p, i64 %b, i64 %a, i64 %d, i64 %c)
  ret void
}

; A varargs function with a fixed argument in the stack. The fixed arguments
; are exchanged, and all variable argument registers are used by fixed ones.
declare i64 @vararg_stack_callee(i64, i64, i64, i64, ...)
define i64 @vararg_stack(i64 %a, i64 %b, i64 %c, i64 %d, ...) {
; CHECK-LABEL: vararg_stack DS 0H
; OPT:        lg {{[0-9]+}},2328(4)
; OPT-NOT:    br
; OPT:        stg {{[0-9]+}},2328(4)
; CHECK:      aghi 4,{{[0-9]+}}
; CHECK-NEXT: br 6
  %r = musttail call i64 (i64, i64, i64, i64, ...) @vararg_stack_callee(i64 %d, i64 %c, i64 %b, i64 %a, ...)
  ret i64 %r
}
