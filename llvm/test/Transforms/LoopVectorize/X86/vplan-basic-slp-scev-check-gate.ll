; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -enable-vplan-basic-slp -vectorize-scev-check-threshold=0 -pass-remarks=loop-vectorize -pass-remarks-analysis=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=NOCHECKS
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -enable-vplan-basic-slp -vplan-slp-over-vplan0-unroll=4 -vectorize-scev-check-threshold=0 -pass-remarks=loop-vectorize -pass-remarks-analysis=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=NOCHECKS
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -enable-vplan-basic-slp -pass-remarks=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s --check-prefix=DEFAULT

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; The stride %s is versioned to 1, which costs a SCEV check. With no SCEV check
; allowed the loop is refused, and the packed plan with it: it is offered to the
; planner only once the scalar-VF plan has passed that gate, so no plan is left
; to vectorize or interleave with.

; NOCHECKS:     loop not vectorized: Too many SCEV assumptions need to be made and checked at runtime
; NOCHECKS-NOT: vectorized loop
; NOCHECKS-NOT: interleaved loop

; DEFAULT: vectorized loop (vectorization width: 8, interleaved count: 4)

define void @strided(ptr noalias %a, ptr noalias %b, i64 %s, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %is = mul i64 %i, %s
  %pa = getelementptr inbounds i32, ptr %a, i64 %is
  %v = load i32, ptr %pa, align 4
  %v1 = add i32 %v, 1
  %pb = getelementptr inbounds i32, ptr %b, i64 %is
  store i32 %v1, ptr %pb, align 4
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}
