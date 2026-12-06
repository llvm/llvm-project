; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -enable-vplan-basic-slp  -disable-output %s
; REQUIRES: asserts
;
; Crash regression: opt must finish.
;
; This test intentionally has no FileCheck lines: the failure it guards against
; is an assertion failure/crash, so success is opt exiting with status 0 (lit
; fails the test on a non-zero exit). It requires asserts because the failure
; is only detected reliably in assertion-enabled builds.
;
; Two ordinary vectorizable loops (@g1, @g2) leave stale VPlan pointers in the
; stack slot that LoopVectorizationPlanner::VPlans reads past its end for @f,
; where the BasicSLP plan is the only plan and is not selected.
define void @g1(ptr noalias %a, ptr noalias %b, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %pb = getelementptr float, ptr %b, i64 %i
  %x = load float, ptr %pb, align 4
  %y = fmul float %x, 3.0
  %pa = getelementptr float, ptr %a, i64 %i
  store float %y, ptr %pa, align 4
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop
exit:
  ret void
}
define void @g2(ptr noalias %a, ptr noalias %b, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %pb = getelementptr float, ptr %b, i64 %i
  %x = load float, ptr %pb, align 4
  %y = fmul float %x, 3.0
  %pa = getelementptr float, ptr %a, i64 %i
  store float %y, ptr %pa, align 4
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop
exit:
  ret void
}
declare float @llvm.maxnum.f32(float, float)
define float @f(ptr noalias %a, ptr noalias %b, ptr noalias %c, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %m = phi float [ 0.0, %entry ], [ %m.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %pb0 = getelementptr float, ptr %b, i64 %i2
  %pb1 = getelementptr float, ptr %pb0, i64 1
  %b0 = load float, ptr %pb0, align 4
  %b1 = load float, ptr %pb1, align 4
  %m.next = call float @llvm.maxnum.f32(float %m, float %b1)
  %pa0 = getelementptr float, ptr %a, i64 %i2
  %pa1 = getelementptr float, ptr %pa0, i64 1
  store float %b0, ptr %pa0, align 4
  store float %b1, ptr %pa1, align 4
  %pc = getelementptr float, ptr %c, i64 %i
  %t = fadd float %b0, 1.0
  store float %t, ptr %pc, align 4
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop
exit:
  ret float %m.next
}
