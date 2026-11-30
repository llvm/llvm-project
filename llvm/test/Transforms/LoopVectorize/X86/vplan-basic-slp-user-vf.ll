; RUN: opt -passes=loop-vectorize -enable-vplan-basic-slp \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-analysis=loop-vectorize \
; RUN:   -disable-output %s 2>&1 | FileCheck %s --check-prefix=USER
; RUN: opt -passes=loop-vectorize \
; RUN:   -pass-remarks=loop-vectorize -pass-remarks-analysis=loop-vectorize \
; RUN:   -disable-output %s 2>&1 | FileCheck %s --check-prefix=USER

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; The packed plan is built before the plan for the user's VF and keeps VF 1,
; so it is never the plan the user asked for. A requested width of 32 has to be
; found past it and kept as is, the same as without BasicSLP, rather than be
; reported as having an invalid cost and replaced by a width the cost model
; picks.

; USER-NOT:  UserVF ignored
; USER:      vectorized loop (vectorization width: 32, interleaved count: 1)

define void @w32(ptr noalias %d, ptr noalias %s, i32 %n) "target-cpu"="haswell" {
entry:
  %cmp52 = icmp sgt i32 %n, 0
  br i1 %cmp52, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:
  %wide.trip.count = zext nneg i32 %n to i64
  br label %for.body

for.cond.cleanup:
  ret void

for.body:
  %indvars.iv = phi i64 [ 0, %for.body.preheader ], [ %indvars.iv.next, %for.body ]
  %0 = shl nuw nsw i64 %indvars.iv, 2
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %s, i64 %0
  %1 = load i32, ptr %arrayidx, align 4
  %mul1 = mul nsw i32 %1, 7
  %add2 = add nsw i32 %mul1, 3
  %arrayidx6 = getelementptr inbounds nuw [4 x i8], ptr %d, i64 %0
  store i32 %add2, ptr %arrayidx6, align 4
  %2 = or disjoint i64 %0, 1
  %arrayidx10 = getelementptr inbounds nuw [4 x i8], ptr %s, i64 %2
  %3 = load i32, ptr %arrayidx10, align 4
  %mul11 = mul nsw i32 %3, 5
  %add12 = add nsw i32 %mul11, 1
  %arrayidx16 = getelementptr inbounds nuw [4 x i8], ptr %d, i64 %2
  store i32 %add12, ptr %arrayidx16, align 4
  %4 = or disjoint i64 %0, 2
  %arrayidx20 = getelementptr inbounds nuw [4 x i8], ptr %s, i64 %4
  %5 = load i32, ptr %arrayidx20, align 4
  %mul21 = mul nsw i32 %5, 9
  %add22 = add nsw i32 %mul21, 11
  %arrayidx26 = getelementptr inbounds nuw [4 x i8], ptr %d, i64 %4
  store i32 %add22, ptr %arrayidx26, align 4
  %6 = or disjoint i64 %0, 3
  %arrayidx30 = getelementptr inbounds nuw [4 x i8], ptr %s, i64 %6
  %7 = load i32, ptr %arrayidx30, align 4
  %mul31 = mul nsw i32 %7, 13
  %add32 = add nsw i32 %mul31, 17
  %arrayidx36 = getelementptr inbounds nuw [4 x i8], ptr %d, i64 %6
  store i32 %add32, ptr %arrayidx36, align 4
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !0
}

!0 = distinct !{!0, !1, !2, !3, !4}
!1 = !{!"llvm.loop.vectorize.width", i32 32}
!2 = !{!"llvm.loop.vectorize.scalable.disable"}
!3 = !{!"llvm.loop.interleave.count", i32 1}
!4 = !{!"llvm.loop.vectorize.enable"}
