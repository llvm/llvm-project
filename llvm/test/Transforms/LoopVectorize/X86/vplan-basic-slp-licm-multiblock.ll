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
; BasicSLP packs the copy b[2i..2i+1] -> a[2i..2i+1]; afterwards the SLP path
; runs VPlanTransforms::licm on a loop region that still has VPlan0's if/then
; CFG, and licm tries to sink the invariant store to %d out of the loop.
define void @f(ptr noalias %a, ptr noalias %b, ptr noalias %d, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %i2 = shl i64 %i, 1
  %pb0 = getelementptr i32, ptr %b, i64 %i2
  %pb1 = getelementptr i32, ptr %pb0, i64 1
  %b0 = load i32, ptr %pb0, align 4
  %b1 = load i32, ptr %pb1, align 4
  %pa0 = getelementptr i32, ptr %a, i64 %i2
  %pa1 = getelementptr i32, ptr %pa0, i64 1
  store i32 %b0, ptr %pa0, align 4
  store i32 %b1, ptr %pa1, align 4
  %t = and i64 %i, 1
  %tc = icmp eq i64 %t, 0
  br i1 %tc, label %then, label %latch
then:
  store i32 5, ptr %d, align 4
  br label %latch
latch:
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop
exit:
  ret void
}
