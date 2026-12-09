; RUN: llc -mtriple=sparc -mattr=+reserve-l0 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=sparcv9 -mattr=+reserve-l0 -verify-machineinstrs < %s | FileCheck %s
; RUN: llc -mtriple=sparc -verify-machineinstrs < %s \
; RUN:   -mattr=+reserve-l0,+reserve-l1,+reserve-l2,+reserve-l3,+reserve-l4,+reserve-l5,+reserve-l6,+reserve-l7 \
; RUN:   | FileCheck %s
; RUN: llc -mtriple=sparcv9 -verify-machineinstrs < %s \
; RUN:   -mattr=+reserve-l0,+reserve-l1,+reserve-l2,+reserve-l3,+reserve-l4,+reserve-l5,+reserve-l6,+reserve-l7 \
; RUN:   | FileCheck %s

;; Reserving %l registers must not turn a function that needs more registers
;; than a leaf procedure has into a leaf procedure. With %l0 reserved, the
;; allocator still uses %l1-%l7, which belong to the caller's register window.
;; With all of the %l registers reserved, it uses %o registers instead, which
;; would clash with the %i registers once they are remapped to %o.

; CHECK-LABEL: many_regs:
; CHECK:       save %sp,
; CHECK:       ret
; CHECK-NEXT:  restore
define i64 @many_regs(i64 %x, ptr %p, ptr %q) {
  %a1 = getelementptr i64, ptr %p, i64 1
  %a2 = getelementptr i64, ptr %p, i64 2
  %a3 = getelementptr i64, ptr %p, i64 3
  %a4 = getelementptr i64, ptr %p, i64 4
  %a5 = getelementptr i64, ptr %p, i64 5
  %a6 = getelementptr i64, ptr %p, i64 6
  %a7 = getelementptr i64, ptr %p, i64 7
  %a8 = getelementptr i64, ptr %p, i64 8
  %a9 = getelementptr i64, ptr %p, i64 9
  %a10 = getelementptr i64, ptr %p, i64 10
  %a11 = getelementptr i64, ptr %p, i64 11
  %a12 = getelementptr i64, ptr %p, i64 12
  %a13 = getelementptr i64, ptr %p, i64 13
  %a14 = getelementptr i64, ptr %p, i64 14
  %t0 = load i64, ptr %p
  %t1 = load i64, ptr %a1
  %t2 = load i64, ptr %a2
  %t3 = load i64, ptr %a3
  %t4 = load i64, ptr %a4
  %t5 = load i64, ptr %a5
  %t6 = load i64, ptr %a6
  %t7 = load i64, ptr %a7
  %t8 = load i64, ptr %a8
  %t9 = load i64, ptr %a9
  %t10 = load i64, ptr %a10
  %t11 = load i64, ptr %a11
  %t12 = load i64, ptr %a12
  %t13 = load i64, ptr %a13
  %t14 = load i64, ptr %a14
  store i64 0, ptr %q
  store i64 %t1, ptr %p
  store i64 %t2, ptr %a1
  store i64 %t3, ptr %a2
  store i64 %t4, ptr %a3
  store i64 %t5, ptr %a4
  store i64 %t6, ptr %a5
  store i64 %t7, ptr %a6
  store i64 %t8, ptr %a7
  store i64 %t9, ptr %a8
  store i64 %t10, ptr %a9
  store i64 %t11, ptr %a10
  store i64 %t12, ptr %a11
  store i64 %t13, ptr %a12
  store i64 %t14, ptr %a13
  store i64 %t0, ptr %a14
  %r = add i64 %x, %t0
  ret i64 %r
}

;; A function that only needs a few registers is still a leaf procedure.

; CHECK-LABEL: few_regs:
; CHECK-NOT:   save
; CHECK:       retl
define i64 @few_regs(i64 %x, i64 %y) {
  %r = add i64 %x, %y
  ret i64 %r
}

;; A tail call's register mask clobbers the %o registers. That does not stop a
;; function from being a leaf procedure.

; CHECK-LABEL: tail_call:
; CHECK-NOT:   save
; CHECK:       call callee
declare void @callee(i64, i64)
define void @tail_call(i64 %x, i64 %y) {
  tail call void @callee(i64 %y, i64 %x)
  ret void
}
