; REQUIRES: asserts
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mcpu=znver4 -force-vector-width=1 -enable-vplan-basic-slp -debug-only=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; At VF 1 a BuildVector is an SLP gather. One built from two loaded values
; pays an insert per lane, priced as the SLP gate priced it; one built from
; constants is a constant vector and is free.

; CHECK: Cost of 1 for VF 1: EMIT vp<{{.*}}> = buildvector ir<%x>, ir<%y>
; CHECK: Cost of 0 for VF 1: EMIT vp<{{.*}}> = buildvector ir<3.000000e+00>, ir<5.000000e+00>
; CHECK: Cost for VF 1: 9

define void @gather(ptr noalias %a, ptr noalias %b, ptr noalias %c, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %pb = getelementptr inbounds float, ptr %b, i64 %i
  %pc = getelementptr inbounds float, ptr %c, i64 %i
  %x = load float, ptr %pb, align 4
  %y = load float, ptr %pc, align 4
  %mx = fmul float %x, 3.0
  %my = fmul float %y, 5.0
  %i2 = shl i64 %i, 1
  %pa0 = getelementptr inbounds float, ptr %a, i64 %i2
  %pa1 = getelementptr inbounds float, ptr %pa0, i64 1
  store float %mx, ptr %pa0, align 4
  store float %my, ptr %pa1, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
