; RUN: opt -passes=loop-vectorize -mtriple=arm64-apple-macosx -mcpu=apple-m1 \
; RUN:     -pass-remarks=loop-vectorize -pass-remarks-analysis=loop-vectorize \
; RUN:     -pass-remarks-missed=loop-vectorize -disable-output %s 2>&1 | FileCheck %s
; RUN: opt -passes=loop-vectorize -mtriple=aarch64 -mcpu=neoverse-v1 \
; RUN:     -tail-folding-policy=must-fold-tail -pass-remarks=loop-vectorize \
; RUN:     -pass-remarks-missed=loop-vectorize -disable-output %s 2>&1 | \
; RUN:     FileCheck --check-prefix=TF %s

; The trip counts of the loops below depend on %stride.

; TODO: Currently VF and IC are chosen based on the original loop's trip count
; and the vector loop never executes.

; Trip count is 1 with %stride == 1, the vector loop can never execute.
; CHECK:      remark: {{.*}} vectorized loop (vectorization width: 2, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_1(ptr noalias %dst, ptr %src, i64 %stride) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %stride
  br i1 %ec, label %loop, label %exit

exit:
  ret void
}

; Trip count is 4 with %stride == 1.
; CHECK:      remark: {{.*}} vectorized loop (vectorization width: 2, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_4(ptr noalias %dst, ptr %src, i64 %stride) {
entry:
  %n = shl i64 %stride, 2
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit

exit:
  ret void
}

; Trip count is 4 with %stride == 1 and the interleave group for the strided
; load of %a requires a scalar epilogue.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 2, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} the cost-model indicates that vectorization is not beneficial
define void @tc_4_requires_scalar_epilogue(ptr noalias %dst, ptr %src, ptr %a, i64 %stride) {
entry:
  %n = shl i64 %stride, 2
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %iv2 = shl nuw nsw i64 %iv, 1
  %gep.a = getelementptr inbounds i64, ptr %a, i64 %iv2
  %la = load i64, ptr %gep.a, align 8
  %add = add i64 %l, %la
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %add, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit

exit:
  ret void
}

; Trip count is 8 with %stride == 1, a scalar epilogue is required and the user
; forces VF 8.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 8, interleaved count: 1)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: 8, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_8_requires_scalar_epilogue(ptr noalias %dst, ptr %src, ptr %a, i64 %stride) {
entry:
  %n = shl i64 %stride, 3
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %iv2 = shl nuw nsw i64 %iv, 1
  %gep.a = getelementptr inbounds i64, ptr %a, i64 %iv2
  %la = load i64, ptr %gep.a, align 8
  %add = add i64 %l, %la
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %add, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit, !llvm.loop !0

exit:
  ret void
}

; Trip count is 4 with %stride == 1 and the user forces VF 8.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 8, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: 8, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_4_forced_vf(ptr noalias %dst, ptr %src, i64 %stride) {
entry:
  %n = shl i64 %stride, 2
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit, !llvm.loop !0

exit:
  ret void
}

; Trip count is 4 with %stride == 1 and the user forces IC 4.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 2, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 4)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_4_forced_ic(ptr noalias %dst, ptr %src, i64 %stride) {
entry:
  %n = shl i64 %stride, 2
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit, !llvm.loop !2

exit:
  ret void
}

; Trip count is 1 with %stride == 1, a scalar epilogue is required and
; vectorization is forced.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 2, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_1_requires_scalar_epilogue(ptr noalias %dst, ptr %src, ptr %a, i64 %stride) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %iv2 = shl nuw nsw i64 %iv, 1
  %gep.a = getelementptr inbounds i64, ptr %a, i64 %iv2
  %la = load i64, ptr %gep.a, align 8
  %add = add i64 %l, %la
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %add, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %stride
  br i1 %ec, label %loop, label %exit, !llvm.loop !7

exit:
  ret void
}

; Trip count is 2 with %stride == 1 and the user forces IC 4.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 2, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 4)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_2_forced_ic(ptr noalias %dst, ptr %src, i64 %stride) {
entry:
  %n = shl i64 %stride, 1
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit, !llvm.loop !2

exit:
  ret void
}

; Trip count is 8 with %stride == 1 and the user forces IC 16.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 2, interleaved count: 16)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 16)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_8_forced_ic(ptr noalias %dst, ptr noalias %src, i64 %stride) {
entry:
  %n = shl nuw nsw i64 %stride, 3
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nuw nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit, !llvm.loop !9

exit:
  ret void
}

; Trip count is 4 with %stride == 1 and the user forces VF 4 and IC 2.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 2)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 2)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_4_forced_vf_ic(ptr noalias %dst, ptr %src, i64 %stride) {
entry:
  %n = shl i64 %stride, 2
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit, !llvm.loop !14

exit:
  ret void
}

; The trip count is at most 12 via the loop guard.
; CHECK: remark: <unknown>:0:0: vectorized loop (vectorization width: 4, interleaved count: 1)
; CHECK-NOT: remark: <unknown>:0:0: Created vector loop never executes
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_bounded_by_ult_guard(ptr %dst, i64 %n) {
entry:
  %pre = icmp ult i64 %n, 13
  br i1 %pre, label %loop, label %exit

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 1, ptr %gep
  %iv.next = add i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}

; The trip count is at most 23 via the loop guard, but VF * IC = 32.
; CHECK: remark: <unknown>:0:0: vectorized loop (vectorization width: 8, interleaved count: 1)
; CHECK-NOT: remark: <unknown>:0:0: Created vector loop never executes
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 8, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_bounded_by_ult_guard_i16(ptr %dst, i64 %n) {
entry:
  %pre = icmp ult i64 %n, 24
  br i1 %pre, label %loop, label %exit

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep = getelementptr inbounds i16, ptr %dst, i64 %iv
  store i16 1, ptr %gep
  %iv.next = add i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}

; The trip count is at most 12 via the loop guard and the user forces VF 16.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 16, interleaved count: 1)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: 16, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_bounded_by_ult_guard_forced_vf(ptr %dst, i64 %n) {
entry:
  %pre = icmp ult i64 %n, 13
  br i1 %pre, label %loop, label %exit

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 1, ptr %gep
  %iv.next = add i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop, !llvm.loop !16

exit:
  ret void
}

; Loops whose trip count is bounded by a loop guard below the minimum
; profitable trip count.

; The trip count is at most 9, and the minimum profitable trip count is 10.
; CHECK: remark: <unknown>:0:0: vectorized loop (vectorization width: 2, interleaved count: 2)
; CHECK-NEXT: remark: <unknown>:0:0: Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_below_min_profitable_tc(ptr %dst, ptr %a, ptr %b, ptr %c, i64 %n) {
entry:
  %g = icmp ult i64 %n, 10
  br i1 %g, label %loop, label %exit

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.a = getelementptr inbounds i64, ptr %a, i64 %iv
  %la = load i64, ptr %gep.a, align 8
  %gep.b = getelementptr inbounds i64, ptr %b, i64 %iv
  %lb = load i64, ptr %gep.b, align 8
  %gep.c = getelementptr inbounds i64, ptr %c, i64 %iv
  %lc = load i64, ptr %gep.c, align 8
  %add = add i64 %la, %lb
  %add2 = add i64 %add, %lc
  %gep.dst = getelementptr inbounds i64, ptr %dst, i64 %iv
  store i64 %add2, ptr %gep.dst, align 8
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}

; The trip count is at most 10, and the minimum profitable trip count is 10.
; CHECK: remark: <unknown>:0:0: vectorized loop (vectorization width: 2, interleaved count: 2)
; CHECK-NOT: remark: <unknown>:0:0: Created vector loop never executes
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_may_be_min_profitable_tc(ptr %dst, ptr %a, ptr %b, ptr %c, i64 %n) {
entry:
  %g = icmp ult i64 %n, 11
  br i1 %g, label %loop, label %exit

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.a = getelementptr inbounds i64, ptr %a, i64 %iv
  %la = load i64, ptr %gep.a, align 8
  %gep.b = getelementptr inbounds i64, ptr %b, i64 %iv
  %lb = load i64, ptr %gep.b, align 8
  %gep.c = getelementptr inbounds i64, ptr %c, i64 %iv
  %lc = load i64, ptr %gep.c, align 8
  %add = add i64 %la, %lb
  %add2 = add i64 %add, %lc
  %gep.dst = getelementptr inbounds i64, ptr %dst, i64 %iv
  store i64 %add2, ptr %gep.dst, align 8
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}

; A scalar epilogue is required by the interleave group for the strided load of
; %a.
; CHECK: remark: <unknown>:0:0: vectorized loop (vectorization width: 2, interleaved count: 2)
; CHECK-NEXT: remark: <unknown>:0:0: Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_equal_min_profitable_tc_requires_scalar_epilogue(ptr %dst, ptr %a, ptr %b, ptr %c, i64 %n) {
entry:
  %g = icmp ult i64 %n, 13
  br i1 %g, label %loop, label %exit

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv2 = shl nuw nsw i64 %iv, 1
  %gep.a = getelementptr inbounds i64, ptr %a, i64 %iv2
  %la = load i64, ptr %gep.a, align 8
  %gep.b = getelementptr inbounds i64, ptr %b, i64 %iv
  %lb = load i64, ptr %gep.b, align 8
  %gep.c = getelementptr inbounds i64, ptr %c, i64 %iv
  %lc = load i64, ptr %gep.c, align 8
  %add = add i64 %la, %lb
  %add2 = add i64 %add, %lc
  %gep.dst = getelementptr inbounds i64, ptr %dst, i64 %iv
  store i64 %add2, ptr %gep.dst, align 8
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}

; Trip count is 15 with %stride == 1 and VF is at least 8.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_15_scalable(ptr noalias %dst, ptr noalias %src, i64 %stride) vscale_range(2,16) "target-features"="+sve" {
entry:
  %n = mul i64 %stride, 15
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit, !llvm.loop !4

exit:
  ret void
}

; The user forces IC 8, but IC 1 is used due to the conditional induction.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 1)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
; TF:     remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define i64 @tc_20_forced_ic_conditional_induction(ptr noalias %dst, ptr %src, i32 %c) {
entry:
  br label %loop.header

loop.header:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop.latch ]
  %idx = phi i64 [ 0, %entry ], [ %idx.1, %loop.latch ]
  %gep.src = getelementptr inbounds i32, ptr %src, i64 %iv
  %l = load i32, ptr %gep.src, align 4
  %cmp = icmp slt i32 %l, %c
  br i1 %cmp, label %then, label %loop.latch

then:
  %gep.dst = getelementptr inbounds i32, ptr %dst, i64 %idx
  store i32 %l, ptr %gep.dst, align 4
  %idx.next = add nsw i64 %idx, 1
  br label %loop.latch

loop.latch:
  %idx.1 = phi i64 [ %idx.next, %then ], [ %idx, %loop.header ]
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, 20
  br i1 %ec, label %exit, label %loop.header, !llvm.loop !11

exit:
  ret i64 %idx.1
}

; The trip count is 0, but applying loop guards loses that information.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_0_range_lost_by_loop_guards(ptr %dst, ptr %src, i1 %c, i32 %n, i64 %stride) {
entry:
  %sel = select i1 %c, i32 0, i32 0
  %guard = icmp sgt i32 %sel, %n
  br i1 %guard, label %exit, label %outer.ph

outer.ph:
  %tc = zext i32 %sel to i64
  br label %outer.header

outer.header:
  br label %inner

inner:
  %iv = phi i64 [ 0, %outer.header ], [ %iv.next, %inner ]
  %ptr.dst = phi ptr [ %dst, %outer.header ], [ %ptr.dst.next, %inner ]
  %stride.sq = mul i64 %stride, %stride
  %off = mul i64 %stride.sq, %iv
  %gep.src = getelementptr i8, ptr %src, i64 %off
  %l = load float, ptr %gep.src, align 4
  store float 0.000000e+00, ptr %ptr.dst, align 4
  %ptr.dst.next = getelementptr i8, ptr %ptr.dst, i64 4
  %iv.next = add i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %tc
  br i1 %ec, label %outer.header, label %inner, !llvm.loop !13

exit:
  ret void
}

; The trip count is 0 or 1, but applying loop guards loses that information.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_0_or_1_range_lost_by_loop_guards(ptr %dst, ptr %src, i1 %c, i32 %n, i64 %stride) {
entry:
  %sel = select i1 %c, i32 0, i32 1
  %guard = icmp sgt i32 %sel, %n
  br i1 %guard, label %exit, label %outer.ph

outer.ph:
  %tc = zext i32 %sel to i64
  br label %outer.header

outer.header:
  br label %inner

inner:
  %iv = phi i64 [ 0, %outer.header ], [ %iv.next, %inner ]
  %ptr.dst = phi ptr [ %dst, %outer.header ], [ %ptr.dst.next, %inner ]
  %stride.sq = mul i64 %stride, %stride
  %off = mul i64 %stride.sq, %iv
  %gep.src = getelementptr i8, ptr %src, i64 %off
  %l = load float, ptr %gep.src, align 4
  store float 0.000000e+00, ptr %ptr.dst, align 4
  %ptr.dst.next = getelementptr i8, ptr %ptr.dst, i64 4
  %iv.next = add i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %tc
  br i1 %ec, label %outer.header, label %inner, !llvm.loop !13

exit:
  ret void
}

; The trip count is 1 or 2 with %stride == 1, but applying loop guards loses
; that information. The user forces IC 4.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 4)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 4)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_1_or_2_range_lost_by_loop_guards_forced_ic(ptr %dst, ptr %src, i1 %c, i32 %n, i64 %stride) {
entry:
  %sel = select i1 %c, i32 1, i32 2
  %guard = icmp sgt i32 %sel, %n
  br i1 %guard, label %exit, label %outer.ph

outer.ph:
  %sel.ext = zext i32 %sel to i64
  %tc = mul i64 %sel.ext, %stride
  br label %outer.header

outer.header:
  br label %inner

inner:
  %iv = phi i64 [ 0, %outer.header ], [ %iv.next, %inner ]
  %off = mul i64 %iv, %stride
  %gep.src = getelementptr inbounds float, ptr %src, i64 %off
  %l = load float, ptr %gep.src, align 4
  %gep.dst = getelementptr inbounds float, ptr %dst, i64 %iv
  store float %l, ptr %gep.dst, align 4
  %iv.next = add i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %tc
  br i1 %ec, label %outer.header, label %inner, !llvm.loop !18

exit:
  ret void
}

; The trip count wraps to 0 with %stride == 1.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 2, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_wraps(ptr noalias %dst, ptr %src, i64 %stride) {
entry:
  %stride.2 = shl i64 %stride, 1
  %n = add i64 %stride.2, -2
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}

; The trip count is at most 15, but profile data estimates 1000 iterations.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 4)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 8, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_at_most_15_profile(ptr noalias %dst, ptr noalias %src, i64 %n) {
entry:
  %tc = and i64 %n, 15
  %c = icmp eq i64 %tc, 0
  br i1 %c, label %exit, label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.src = getelementptr inbounds i8, ptr %src, i64 %iv
  %l = load i8, ptr %gep.src, align 1
  %add = add i8 %l, 10
  %gep.dst = getelementptr inbounds i8, ptr %dst, i64 %iv
  store i8 %add, ptr %gep.dst, align 1
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %tc
  br i1 %ec, label %exit, label %loop, !prof !19

exit:
  ret void
}

; Trip count is 2 * vscale with %stride == 1 and profile data estimates 1000
; iterations.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
; TF:     remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 1)
; TF-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_2_vscale_strided_profile(ptr noalias %dst, ptr noalias %src, i64 %stride) vscale_range(1,16) "target-features"="+sve" {
entry:
  %vscale = call i64 @llvm.vscale.i64()
  %vscale.x2 = shl nuw nsw i64 %vscale, 1
  %n = mul nuw nsw i64 %vscale.x2, %stride
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %iv.next = add nuw nsw i64 %iv, 1
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i64, ptr %src, i64 %idx
  %l = load i64, ptr %gep.src, align 8
  %gep.dst = getelementptr i64, ptr %dst, i64 %iv
  store i64 %l, ptr %gep.dst, align 8
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop, label %exit, !prof !20

exit:
  ret void
}

declare i64 @llvm.vscale.i64()

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.vectorize.width", i32 8}
!2 = distinct !{!2, !3}
!3 = !{!"llvm.loop.interleave.count", i32 4}
!4 = distinct !{!4, !5, !6}
!5 = !{!"llvm.loop.vectorize.width", i32 4}
!6 = !{!"llvm.loop.vectorize.scalable.enable"}
!7 = distinct !{!7, !8}
!8 = !{!"llvm.loop.vectorize.enable"}
!9 = distinct !{!9, !10}
!10 = !{!"llvm.loop.interleave.count", i32 16}
!11 = distinct !{!11, !12, !5}
!12 = !{!"llvm.loop.interleave.count", i32 8}
!13 = distinct !{!13, !5}
!14 = distinct !{!14, !5, !15}
!15 = !{!"llvm.loop.interleave.count", i32 2}
!16 = distinct !{!16, !17}
!17 = !{!"llvm.loop.vectorize.width", i32 16}
!18 = distinct !{!18, !3}
!19 = !{!"branch_weights", i32 1, i32 999}
!20 = !{!"branch_weights", i32 999, i32 1}
