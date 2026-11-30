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
; A switch in the loop body plus an 8-lane packable mul/store group. VPlan0 keeps
; the switch as `EMIT switch`; the regular pipeline lowers it during
; linearization, but the BasicSLP plan is built from VPlan0 and executes it raw.
define i64 @f(ptr noalias %a, ptr noalias %b, ptr noalias %c, ptr noalias %d, i64 %n) {
entry:
  %cmp0 = icmp sgt i64 %n, 0
  br i1 %cmp0, label %loop, label %exit
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %iw = mul nuw nsw i64 %i, 8
  %ix0 = add nuw nsw i64 %iw, 0
  %pb0 = getelementptr i32, ptr %b, i64 %ix0
  %b0 = load i32, ptr %pb0, align 4
  %pc0 = getelementptr i32, ptr %c, i64 %ix0
  %c0 = load i32, ptr %pc0, align 4
  %x0 = mul i32 %b0, %c0
  %pa0 = getelementptr i32, ptr %a, i64 %ix0
  store i32 %x0, ptr %pa0, align 4
  %ix1 = add nuw nsw i64 %iw, 1
  %pb1 = getelementptr i32, ptr %b, i64 %ix1
  %b1 = load i32, ptr %pb1, align 4
  %pc1 = getelementptr i32, ptr %c, i64 %ix1
  %c1 = load i32, ptr %pc1, align 4
  %x1 = mul i32 %b1, %c1
  %pa1 = getelementptr i32, ptr %a, i64 %ix1
  store i32 %x1, ptr %pa1, align 4
  %ix2 = add nuw nsw i64 %iw, 2
  %pb2 = getelementptr i32, ptr %b, i64 %ix2
  %b2 = load i32, ptr %pb2, align 4
  %pc2 = getelementptr i32, ptr %c, i64 %ix2
  %c2 = load i32, ptr %pc2, align 4
  %x2 = mul i32 %b2, %c2
  %pa2 = getelementptr i32, ptr %a, i64 %ix2
  store i32 %x2, ptr %pa2, align 4
  %ix3 = add nuw nsw i64 %iw, 3
  %pb3 = getelementptr i32, ptr %b, i64 %ix3
  %b3 = load i32, ptr %pb3, align 4
  %pc3 = getelementptr i32, ptr %c, i64 %ix3
  %c3 = load i32, ptr %pc3, align 4
  %x3 = mul i32 %b3, %c3
  %pa3 = getelementptr i32, ptr %a, i64 %ix3
  store i32 %x3, ptr %pa3, align 4
  %ix4 = add nuw nsw i64 %iw, 4
  %pb4 = getelementptr i32, ptr %b, i64 %ix4
  %b4 = load i32, ptr %pb4, align 4
  %pc4 = getelementptr i32, ptr %c, i64 %ix4
  %c4 = load i32, ptr %pc4, align 4
  %x4 = mul i32 %b4, %c4
  %pa4 = getelementptr i32, ptr %a, i64 %ix4
  store i32 %x4, ptr %pa4, align 4
  %ix5 = add nuw nsw i64 %iw, 5
  %pb5 = getelementptr i32, ptr %b, i64 %ix5
  %b5 = load i32, ptr %pb5, align 4
  %pc5 = getelementptr i32, ptr %c, i64 %ix5
  %c5 = load i32, ptr %pc5, align 4
  %x5 = mul i32 %b5, %c5
  %pa5 = getelementptr i32, ptr %a, i64 %ix5
  store i32 %x5, ptr %pa5, align 4
  %ix6 = add nuw nsw i64 %iw, 6
  %pb6 = getelementptr i32, ptr %b, i64 %ix6
  %b6 = load i32, ptr %pb6, align 4
  %pc6 = getelementptr i32, ptr %c, i64 %ix6
  %c6 = load i32, ptr %pc6, align 4
  %x6 = mul i32 %b6, %c6
  %pa6 = getelementptr i32, ptr %a, i64 %ix6
  store i32 %x6, ptr %pa6, align 4
  %ix7 = add nuw nsw i64 %iw, 7
  %pb7 = getelementptr i32, ptr %b, i64 %ix7
  %b7 = load i32, ptr %pb7, align 4
  %pc7 = getelementptr i32, ptr %c, i64 %ix7
  %c7 = load i32, ptr %pc7, align 4
  %x7 = mul i32 %b7, %c7
  %pa7 = getelementptr i32, ptr %a, i64 %ix7
  store i32 %x7, ptr %pa7, align 4
  %sel = and i32 %b0, 3
  switch i32 %sel, label %latch [
    i32 0, label %s0
    i32 1, label %s1
    i32 2, label %s2
  ]
s0:
  %pd0 = getelementptr i32, ptr %d, i64 %i
  store i32 10, ptr %pd0, align 4
  br label %latch
s1:
  %pd1 = getelementptr i32, ptr %d, i64 %i
  store i32 %b1, ptr %pd1, align 4
  br label %latch
s2:
  %pd2 = getelementptr i32, ptr %d, i64 %i
  store i32 %x2, ptr %pd2, align 4
  br label %latch
latch:
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop
exit:
  ret i64 0
}
