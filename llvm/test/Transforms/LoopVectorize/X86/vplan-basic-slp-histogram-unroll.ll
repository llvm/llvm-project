; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -force-vector-width=1 -enable-histogram-loop-vectorization -enable-vplan-basic-slp -vplan-slp-over-vplan0-unroll=4 -vplan-verify-each -pass-remarks=loop-vectorize -S < %s 2>&1 | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; LAA calls the bucket update unsafe, and Legal accepts it only as a histogram,
; which the widened plans serialize with an intrinsic. The unroller instead put
; every copy's load of a bucket ahead of every copy's store, so copies hitting
; one bucket lost increments. Such a loop is packed as a single iteration
; instead.

; CHECK: vectorized loop (vectorization width: 1, interleaved count: 1)
; CHECK-LABEL: define void @histogram(
; CHECK:       vector.body:
; CHECK:         [[BUCKET:%.*]] = getelementptr inbounds i32, ptr %buckets,
; CHECK-NEXT:    [[OLD:%.*]] = load i32, ptr [[BUCKET]], align 4
; CHECK-NEXT:    [[NEW:%.*]] = add nsw i32 [[OLD]], 1
; CHECK-NEXT:    store i32 [[NEW]], ptr [[BUCKET]], align 4
; CHECK-NOT:     add nsw i32 {{.*}}, 1
; CHECK:         store <2 x float>
; CHECK:         br i1

define void @histogram(ptr noalias %buckets, ptr readonly %idx, ptr noalias %a, ptr noalias %d, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %gi = getelementptr inbounds i32, ptr %idx, i64 %i
  %ix = load i32, ptr %gi, align 4
  %ix64 = zext i32 %ix to i64
  %gbk = getelementptr inbounds i32, ptr %buckets, i64 %ix64
  %bv = load i32, ptr %gbk, align 4
  %inc = add nsw i32 %bv, 1
  store i32 %inc, ptr %gbk, align 4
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
