; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -force-vector-width=1 -enable-vplan-basic-slp -vplan-verify-each -pass-remarks=loop-vectorize -S < %s 2>&1 | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; A width of 1 in the loop metadata is what vectorize(disable) and
; vectorize_width(1) lower to. Packing is vectorization too, so such a loop is
; not packed, while -force-vector-width=1 alone still lets the SLP plan compete.
; An interleave count next to the width is still honored.

; CHECK: remark: {{.*}} vectorized loop (vectorization width: 1, interleaved count: 1)
; CHECK-NOT: remark: {{.*}} vectorized loop
; CHECK: remark: {{.*}} interleaved loop (interleaved count: 2)
; CHECK-NOT: remark: {{.*}} vectorized loop

; CHECK-LABEL: define void @no_hint(
; CHECK:         store <2 x float>

; CHECK-LABEL: define void @width_one(
; CHECK-NOT:     x float>
; CHECK:         ret void

; CHECK-LABEL: define void @width_one_ic2(
; CHECK-NOT:     x float>
; CHECK:         ret void

define void @no_hint(ptr noalias %a, ptr noalias %b, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %i21 = or disjoint i64 %i2, 1
  %pb0 = getelementptr inbounds float, ptr %b, i64 %i2
  %pb1 = getelementptr inbounds float, ptr %b, i64 %i21
  %b0 = load float, ptr %pb0, align 4
  %b1 = load float, ptr %pb1, align 4
  %m0 = fmul float %b0, 3.0
  %m1 = fmul float %b1, 5.0
  %pa0 = getelementptr inbounds float, ptr %a, i64 %i2
  %pa1 = getelementptr inbounds float, ptr %a, i64 %i21
  store float %m0, ptr %pa0, align 4
  store float %m1, ptr %pa1, align 4
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %i.next, %n
  br i1 %c, label %exit, label %loop

exit:
  ret void
}

define void @width_one(ptr noalias %a, ptr noalias %b, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %i21 = or disjoint i64 %i2, 1
  %pb0 = getelementptr inbounds float, ptr %b, i64 %i2
  %pb1 = getelementptr inbounds float, ptr %b, i64 %i21
  %b0 = load float, ptr %pb0, align 4
  %b1 = load float, ptr %pb1, align 4
  %m0 = fmul float %b0, 3.0
  %m1 = fmul float %b1, 5.0
  %pa0 = getelementptr inbounds float, ptr %a, i64 %i2
  %pa1 = getelementptr inbounds float, ptr %a, i64 %i21
  store float %m0, ptr %pa0, align 4
  store float %m1, ptr %pa1, align 4
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %i.next, %n
  br i1 %c, label %exit, label %loop, !llvm.loop !0

exit:
  ret void
}

define void @width_one_ic2(ptr noalias %a, ptr noalias %b, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %i21 = or disjoint i64 %i2, 1
  %pb0 = getelementptr inbounds float, ptr %b, i64 %i2
  %pb1 = getelementptr inbounds float, ptr %b, i64 %i21
  %b0 = load float, ptr %pb0, align 4
  %b1 = load float, ptr %pb1, align 4
  %m0 = fmul float %b0, 3.0
  %m1 = fmul float %b1, 5.0
  %pa0 = getelementptr inbounds float, ptr %a, i64 %i2
  %pa1 = getelementptr inbounds float, ptr %a, i64 %i21
  store float %m0, ptr %pa0, align 4
  store float %m1, ptr %pa1, align 4
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %i.next, %n
  br i1 %c, label %exit, label %loop, !llvm.loop !3

exit:
  ret void
}

!0 = distinct !{!0, !1, !2}
!1 = !{!"llvm.loop.vectorize.width", i32 1}
!2 = !{!"llvm.loop.vectorize.scalable.disable"}
!3 = distinct !{!3, !1, !4}
!4 = !{!"llvm.loop.interleave.count", i32 2}
