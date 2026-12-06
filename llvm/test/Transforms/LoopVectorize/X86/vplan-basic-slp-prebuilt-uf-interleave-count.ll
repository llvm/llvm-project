; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -force-vector-width=1 -enable-vplan-basic-slp -vplan-slp-over-vplan0-unroll=2 -vplan-verify-each -pass-remarks=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=UF2
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -force-vector-width=1 -enable-vplan-basic-slp -vplan-slp-over-vplan0-unroll=4 -vplan-verify-each -pass-remarks=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=UF4

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; A body unrolled before it was packed has its interleave count fixed: the
; copies are in the plan already and its index step is written in terms of
; VF * UF, so the count reported here has to be the factor the body was built
; with. Keeping the default of 1 would hand execution a plan whose only UF is
; the prebuilt one.

; The second loop is packed at factor 2 and refused at factor 4; see there.

; UF2:         vectorized loop (vectorization width: 1, interleaved count: 2)
; UF2:         vectorized loop (vectorization width: 1, interleaved count: 2)
; UF2-NOT:     interleaved count:
; UF4:         vectorized loop (vectorization width: 1, interleaved count: 4)
; UF4-NOT:     interleaved count:

define void @pair(ptr noalias %a, ptr noalias %b, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %o = shl nsw i64 %i, 1
  %o1 = or disjoint i64 %o, 1
  %ap0 = getelementptr inbounds i32, ptr %a, i64 %o
  %ap1 = getelementptr inbounds i32, ptr %a, i64 %o1
  %bp0 = getelementptr inbounds i32, ptr %b, i64 %o
  %bp1 = getelementptr inbounds i32, ptr %b, i64 %o1
  %v0 = load i32, ptr %bp0, align 8
  %v1 = load i32, ptr %bp1, align 4
  %r0 = add nsw i32 %v0, 1
  %r1 = add nsw i32 %v1, 2
  store i32 %r0, ptr %ap0, align 8
  store i32 %r1, ptr %ap1, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; The trip count is 2, and SCEV analyses the induction without runtime checks.
; At factor 2 both iterations become one packed iteration. Factor 4 would need
; a scalar remainder, which a trip count this low does not allow, so the unroll
; factor is reset to 1 and there is nothing left to pack.

define void @only_slp_plan(ptr %dst) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep = getelementptr i32, ptr %dst, i64 %iv
  store i32 0, ptr %gep, align 4
  %sext = shl i64 %iv, 48
  %step = ashr i64 %sext, 48
  %iv.next = add i64 %step, 1
  %iv.trunc = trunc i64 %iv to i16
  %ec = icmp slt i16 %iv.trunc, 1
  br i1 %ec, label %loop, label %exit

exit:
  ret void
}
