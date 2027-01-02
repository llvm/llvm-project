; RUN: llc -mtriple=i686-unknown-linux-gnu -mattr=+sse2 -O0 -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=i686-unknown-linux-gnu -mattr=+sse2 -O2 -global-isel -global-isel-abort=1 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=i686-unknown-linux-gnu -mattr=+sse2 -O0 -global-isel -global-isel-abort=1 -stop-after=legalizer < %s | FileCheck %s --check-prefix=LEGALIZE

; A stack argument used by a comparison can stay in an XMM register.
define i1 @cmp_arg(double %x) {
; CHECK-LABEL: cmp_arg:
; CHECK: ucomisd
; CHECK: retl
; LEGALIZE-LABEL: name: cmp_arg
; LEGALIZE: [[ARG:%[0-9]+]]:_(s64) = G_LOAD
; LEGALIZE: G_FCMP floatpred(olt), [[ARG]](s64)
entry:
  %cmp = fcmp olt double %x, 1.5
  ret i1 %cmp
}

; The i386 ABI returns the SSE2 result in ST(0).
define double @add_arg(double %x) {
; CHECK-LABEL: add_arg:
; CHECK: addsd
; CHECK: movsd {{.*}}, {{.*}}(%esp)
; CHECK: fldl
; CHECK: retl
; LEGALIZE-LABEL: name: add_arg
; LEGALIZE: [[SUM:%[0-9]+]]:_(s64) = G_FADD
; LEGALIZE: G_STORE [[SUM]](s64)
; LEGALIZE: G_FPEXTLOAD
entry:
  %sum = fadd double %x, 1.0
  ret double %sum
}

define i1 @cmp_phi(double %x, double %y, i1 %c) {
; CHECK-LABEL: cmp_phi:
; CHECK: ucomisd
; CHECK: retl
; LEGALIZE-LABEL: name: cmp_phi
; LEGALIZE: [[PHI:%[0-9]+]]:_(s64) = G_PHI
; LEGALIZE: G_FCMP floatpred(olt), [[PHI]](s64)
entry:
  br i1 %c, label %a, label %b
a:
  br label %tail
b:
  br label %tail
tail:
  %r = phi double [ %x, %a ], [ %y, %b ]
  %cmp = fcmp olt double %r, 1.5
  ret i1 %cmp
}

define double @add_phi(double %x, double %y, i1 %c) {
; CHECK-LABEL: add_phi:
; CHECK: addsd
; CHECK: fldl
; CHECK: retl
entry:
  br i1 %c, label %a, label %b
a:
  br label %tail
b:
  br label %tail
tail:
  %r = phi double [ %x, %a ], [ %y, %b ]
  %sum = fadd double %r, 1.0
  ret double %sum
}

define double @loop_phi(double %x, double %y, i1 %c) {
; CHECK-LABEL: loop_phi:
; CHECK: addsd
; CHECK: ucomisd
; CHECK: fldl
; CHECK: retl
; LEGALIZE-LABEL: name: loop_phi
; LEGALIZE: [[FIRST:%[0-9]+]]:_(s64) = G_PHI
; LEGALIZE: [[ACC:%[0-9]+]]:_(s64) = G_PHI [[FIRST]](s64)
; LEGALIZE: G_FADD [[ACC]]
entry:
  br i1 %c, label %a, label %b
a:
  br label %tail
b:
  br label %tail
tail:
  %r = phi double [ %x, %a ], [ %y, %b ]
  br label %loop
loop:
  %v = phi double [ %r, %tail ], [ %next, %loop ]
  %next = fadd double %v, 1.0
  %cmp = fcmp olt double %next, 1.5
  br i1 %cmp, label %loop, label %exit
exit:
  ret double %next
}

; A scalar integer load of the same width still needs two GPRs.
define i64 @integer_arg(i64 %x) {
; CHECK-LABEL: integer_arg:
; CHECK: movl
; CHECK: movl
; CHECK: retl
; LEGALIZE-LABEL: name: integer_arg
; LEGALIZE: [[LO:%[0-9]+]]:_(s32) = G_LOAD
; LEGALIZE: [[HI:%[0-9]+]]:_(s32) = G_LOAD
; LEGALIZE: $eax = COPY [[LO]](s32)
; LEGALIZE-NEXT: $edx = COPY [[HI]](s32)
entry:
  ret i64 %x
}
