; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -force-vector-width=1 -enable-vplan-basic-slp -vplan-slp-over-vplan0-unroll=4 -vplan-verify-each -pass-remarks=loop-vectorize -S < %s 2>&1 | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; The running sum is stored to the invariant %p every iteration. The widened
; plans sink that store into the middle block, but the substrate keeps it in the
; body, so an unrolled body had each copy store its own partial sum and left the
; last copy's in memory. Such a loop is packed as a single iteration instead.

; CHECK: vectorized loop (vectorization width: 1, interleaved count: 1)
; CHECK-LABEL: define void @sum_to_invariant(
; CHECK:       vector.body:
; CHECK:         store <2 x float>
; CHECK:         store i32 [[SUM:%.*]], ptr %p, align 4
; CHECK-NOT:     store i32 {{.*}}, ptr %p
; CHECK:         br i1

define void @sum_to_invariant(ptr noalias %a, ptr noalias %d, ptr noalias %c, ptr noalias %p, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi i32 [ 0, %entry ], [ %sum.next, %loop ]
  %o = shl nuw nsw i64 %i, 1
  %p0 = getelementptr inbounds float, ptr %a, i64 %o
  %p1 = getelementptr inbounds float, ptr %p0, i64 1
  %x0 = load float, ptr %p0, align 4
  %x1 = load float, ptr %p1, align 4
  %q0 = getelementptr inbounds float, ptr %d, i64 %o
  %q1 = getelementptr inbounds float, ptr %q0, i64 1
  %m0 = fmul float %x0, 3.0
  %m1 = fmul float %x1, 5.0
  store float %m0, ptr %q0, align 4
  store float %m1, ptr %q1, align 4
  %gc = getelementptr inbounds i32, ptr %c, i64 %i
  %vc = load i32, ptr %gc, align 4
  %sum.next = add i32 %sum, %vc
  store i32 %sum.next, ptr %p, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
