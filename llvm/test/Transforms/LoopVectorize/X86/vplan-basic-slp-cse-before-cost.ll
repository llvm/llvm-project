; REQUIRES: asserts

; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -force-vector-width=1 -enable-vplan-basic-slp -vplan-slp-over-vplan0-unroll=2 -vplan-verify-each -debug-only=loop-vectorize -disable-output %s 2>&1 | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Both loads of a[i] pack into a load of the same two lanes. cse merges the two
; packs before the plan is costed, so only one is priced.

; CHECK-LABEL: LV: Checking a loop in 'same_address_twice'
; CHECK:       Cost of 1 for VF 1: WIDEN ir<%x> = load ir<%pa>, align 4 (width 2)
; CHECK-NOT:   WIDEN ir<%y> = load
; CHECK:       Cost of 1 for VF 1: WIDEN ir<%s> = add ir<%x>, ir<%x> (width 2)
; CHECK:       Cost for VF 1: 5

define void @same_address_twice(ptr noalias %a, ptr noalias %c, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %pa = getelementptr inbounds i32, ptr %a, i64 %i
  %x = load i32, ptr %pa, align 4
  %y = load i32, ptr %pa, align 4
  %s = add i32 %x, %y
  %pc = getelementptr inbounds i32, ptr %c, i64 %i
  store i32 %s, ptr %pc, align 4
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}
