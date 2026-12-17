; RUN: opt -S -passes=inline -inline-threshold=0 < %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,BONUS
; RUN: opt -S -passes=inline -inline-threshold=0 \
; RUN:   -linkonce-odr-sharing-probability=100 < %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,NOBONUS
; RUN: opt -S -passes=inline -inline-threshold=0 \
; RUN:   -linkonce-odr-sharing-probability=-1 < %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,NOBONUS

; Once its only call is inlined, the linkonce_odr body is dropped.
; BONUS-NOT:   define linkonce_odr i32 @sole_callee(
; NOBONUS:     define linkonce_odr i32 @sole_callee(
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

; CHECK-LABEL: define i32 @caller_sole(
; BONUS-NOT:     call i32 @sole_callee(i32 %n)
; NOBONUS:       call i32 @sole_callee(i32 %n)
define i32 @caller_sole(i32 %n) {
  %r = call i32 @sole_callee(i32 %n)
  ret i32 %r
}

define linkonce_odr i32 @multi_callee(i32 %x) {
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

; CHECK-LABEL: define i32 @caller_multi_a(
; CHECK:         call i32 @multi_callee(i32 %n)
define i32 @caller_multi_a(i32 %n) {
  %r = call i32 @multi_callee(i32 %n)
  ret i32 %r
}

; CHECK-LABEL: define i32 @caller_multi_b(
; CHECK:         call i32 @multi_callee(i32 %n)
define i32 @caller_multi_b(i32 %n) {
  %r = call i32 @multi_callee(i32 %n)
  ret i32 %r
}

define weak_odr i32 @weak_odr_callee(i32 %x) {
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

; CHECK-LABEL: define i32 @caller_weak_odr(
; CHECK:         call i32 @weak_odr_callee(i32 %n)
define i32 @caller_weak_odr(i32 %n) {
  %r = call i32 @weak_odr_callee(i32 %n)
  ret i32 %r
}
