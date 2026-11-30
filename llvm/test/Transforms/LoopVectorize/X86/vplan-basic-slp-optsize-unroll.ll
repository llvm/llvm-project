; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -force-vector-width=1 -enable-vplan-basic-slp -vplan-slp-over-vplan0-unroll=2 -vplan-verify-each -pass-remarks=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Under optsize the cost model allows no scalar epilogue, and a body unrolled
; before packing leaves its remainder to one. With an unknown trip count the
; loop is packed as a single iteration instead; with a constant trip count the
; unroll factor divides, there is no remainder and the copies are kept.

; CHECK: vectorized loop (vectorization width: 1, interleaved count: 1)
; CHECK: vectorized loop (vectorization width: 1, interleaved count: 2)

define void @unknown_tc(ptr noalias %a, ptr noalias %d, i64 %n) optsize {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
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
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @divisible_tc(ptr noalias %a, ptr noalias %d) optsize {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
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
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 1000
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
