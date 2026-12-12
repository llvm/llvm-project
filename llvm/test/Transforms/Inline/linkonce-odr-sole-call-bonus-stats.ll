; RUN: opt -passes='print<inline-cost>' -disable-output < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,DEFAULT
; RUN: opt -passes='print<inline-cost>' -disable-output \
; RUN:   -linkonce-odr-sharing-probability=50 < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,HALF
; RUN: opt -passes='print<inline-cost>' -disable-output \
; RUN:   -linkonce-odr-sharing-probability=100 < %s 2>&1 \
; RUN:   | FileCheck %s --check-prefixes=CHECK,OFF

define linkonce_odr i32 @sole_callee(i32 %x) {
  %a1 = add i32 %x, 1
  %a2 = add i32 %a1, 2
  %a3 = add i32 %a2, 3
  %a4 = add i32 %a3, 4
  %a5 = add i32 %a4, 5
  %a6 = add i32 %a5, 6
  %a7 = add i32 %a6, 7
  %a8 = add i32 %a7, 8
  %a9 = add i32 %a8, 9
  %a10 = add i32 %a9, 10
  %a11 = add i32 %a10, 11
  %a12 = add i32 %a11, 12
  ret i32 %a12
}

; CHECK-LABEL: Analyzing call of sole_callee... (caller:caller_sole)
; DEFAULT:     LinkOnceODRBonusApplied: 52
; HALF:        LinkOnceODRBonusApplied: 32
; OFF:         LinkOnceODRBonusApplied: 0
define i32 @caller_sole(i32 %n) {
  %r = call i32 @sole_callee(i32 %n)
  ret i32 %r
}

; Internal linkage gets no LinkOnceODRBonus.
define internal i32 @local_callee(i32 %x) {
  %a = add i32 %x, 1
  ret i32 %a
}

; CHECK-LABEL: Analyzing call of local_callee... (caller:caller_local)
; CHECK:       LinkOnceODRBonusApplied: 0
define i32 @caller_local(i32 %n) {
  %r = call i32 @local_callee(i32 %n)
  ret i32 %r
}

define linkonce_odr i32 @multi_callee(i32 %x) {
  %a = add i32 %x, 1
  ret i32 %a
}

; CHECK-LABEL: Analyzing call of multi_callee... (caller:caller_multi)
; CHECK:       LinkOnceODRBonusApplied: 0
; CHECK-LABEL: Analyzing call of multi_callee... (caller:caller_multi)
; CHECK:       LinkOnceODRBonusApplied: 0
define i32 @caller_multi(i32 %n) {
  %r1 = call i32 @multi_callee(i32 %n)
  %r2 = call i32 @multi_callee(i32 %r1)
  ret i32 %r2
}
