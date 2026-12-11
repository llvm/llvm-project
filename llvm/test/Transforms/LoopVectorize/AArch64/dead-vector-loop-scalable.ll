; RUN: opt -passes=loop-vectorize -mtriple=aarch64 -mattr=+sve \
; RUN:     -pass-remarks=loop-vectorize -pass-remarks-analysis=loop-vectorize \
; RUN:     -disable-output %s 2>&1 | FileCheck %s

; Trip count is 2 * vscale and the user forces VF vscale x 4.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 1)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
define void @tc_2_vscale_forced_vf(ptr noalias %dst, ptr noalias %src) vscale_range(2,16) {
entry:
  %vscale = call i64 @llvm.vscale.i64()
  %n = mul nuw nsw i64 %vscale, 2
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.src = getelementptr inbounds i32, ptr %src, i64 %iv
  %l = load i32, ptr %gep.src, align 1
  %gep.dst = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 %l, ptr %gep.dst, align 1
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop, !llvm.loop !0

exit:
  ret void
}

; Trip count is 4 * vscale, a scalar epilogue is required and the user forces
; VF vscale x 4.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 1)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
define void @tc_4_vscale_requires_scalar_epilogue(ptr noalias %dst, ptr noalias %src, ptr noalias %a) vscale_range(2,16) {
entry:
  %vscale = call i64 @llvm.vscale.i64()
  %n = mul nuw nsw i64 %vscale, 4
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.src = getelementptr inbounds i32, ptr %src, i64 %iv
  %l = load i32, ptr %gep.src, align 1
  %iv2 = shl nuw nsw i64 %iv, 1
  %gep.a = getelementptr inbounds i32, ptr %a, i64 %iv2
  %la = load i32, ptr %gep.a, align 1
  %add = add i32 %l, %la
  %gep.dst = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 %add, ptr %gep.dst, align 1
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop, !llvm.loop !0

exit:
  ret void
}

; Trip count is vscale and the user forces VF vscale x 4.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 1)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_vscale_forced_vf(ptr noalias %dst, ptr noalias %src) vscale_range(2,16) {
entry:
  %n = call i64 @llvm.vscale.i64()
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.src = getelementptr inbounds i32, ptr %src, i64 %iv
  %l = load i32, ptr %gep.src, align 1
  %gep.dst = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 %l, ptr %gep.dst, align 1
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop, !llvm.loop !0

exit:
  ret void
}

; Trip count is 2 * vscale with %stride == 1.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 2, interleaved count: 2)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
define void @tc_2_vscale_strided(ptr noalias %dst, ptr noalias %src, i64 %stride) vscale_range(1,16) {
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
  br i1 %ec, label %loop, label %exit

exit:
  ret void
}

; Trip count is vscale, at most 16, and the user forces VF 16.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 16, interleaved count: 2)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
define void @tc_vscale_forced_fixed_vf(ptr noalias %dst, ptr noalias %src) vscale_range(2,16) {
entry:
  %n = call i64 @llvm.vscale.i64()
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.src = getelementptr inbounds i8, ptr %src, i64 %iv
  %l = load i8, ptr %gep.src, align 1
  %gep.dst = getelementptr inbounds i8, ptr %dst, i64 %iv
  store i8 %l, ptr %gep.dst, align 1
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop, !llvm.loop !3

exit:
  ret void
}

; Trip count is 2 * vscale without nuw and the user forces VF vscale x 4.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 2)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_2_vscale_no_nuw_forced_vf(ptr noalias %dst, ptr noalias %src) {
entry:
  %vscale = call i64 @llvm.vscale.i64()
  %n = mul i64 %vscale, 2
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.src = getelementptr inbounds i8, ptr %src, i64 %iv
  %l = load i8, ptr %gep.src, align 1
  %gep.dst = getelementptr inbounds i8, ptr %dst, i64 %iv
  store i8 %l, ptr %gep.dst, align 1
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop, !llvm.loop !0

exit:
  ret void
}

; Trip count is 4 * vscale, at most 64, and the user forces VF 16.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 16, interleaved count: 4)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
define i32 @tc_4_vscale_forced_fixed_vf_ic(ptr %src) vscale_range(1,16) "target-cpu"="neoverse-v2" "target-features"="+sve" {
entry:
  %vscale = call i64 @llvm.vscale.i64()
  %n = mul nuw nsw i64 %vscale, 4
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %red = phi i32 [ 0, %entry ], [ %red.next, %loop ]
  %gep.src = getelementptr inbounds i32, ptr %src, i64 %iv
  %l = load i32, ptr %gep.src, align 4
  %red.next = add i32 %red, %l
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop, !llvm.loop !3

exit:
  ret i32 %red.next
}

; Trip count is 32, vscale is at least 4 and the user forces VF vscale x 4. The
; interleave count is estimated using the tuning vscale of 2.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
define i32 @tc_32_vscale_range_4_forced_vf(ptr %src) vscale_range(4,16) "target-cpu"="neoverse-v1" {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %red = phi i32 [ 0, %entry ], [ %red.next, %loop ]
  %gep.src = getelementptr inbounds i32, ptr %src, i64 %iv
  %l = load i32, ptr %gep.src, align 4
  %red.next = add i32 %red, %l
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, 32
  br i1 %ec, label %exit, label %loop, !llvm.loop !0

exit:
  ret i32 %red.next
}

; Trip count is 4 * vscale without nuw and the user forces VF vscale x 4 and
; IC 2.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 2)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_4_vscale_no_nuw_forced_vf_ic(ptr noalias %dst, ptr noalias %src) {
entry:
  %vscale = call i64 @llvm.vscale.i64()
  %n = mul i64 %vscale, 4
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.src = getelementptr inbounds i32, ptr %src, i64 %iv
  %l = load i32, ptr %gep.src, align 1
  %gep.dst = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 %l, ptr %gep.dst, align 1
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop, !llvm.loop !5

exit:
  ret void
}

; Trip count is 20 and the user forces VF vscale x 4 and IC 8, without a
; known range of vscale.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: vscale x 4, interleaved count: 8)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_20_forced_scalable_vf_ic(ptr noalias %dst, ptr noalias %src) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %gep.src = getelementptr inbounds i32, ptr %src, i64 %iv
  %l = load i32, ptr %gep.src, align 1
  %gep.dst = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 %l, ptr %gep.dst, align 1
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, 20
  br i1 %ec, label %exit, label %loop, !llvm.loop !7

exit:
  ret void
}

declare i64 @llvm.vscale.i64()

!0 = distinct !{!0, !1, !2}
!1 = !{!"llvm.loop.vectorize.width", i32 4}
!2 = !{!"llvm.loop.vectorize.scalable.enable"}
!3 = distinct !{!3, !4}
!4 = !{!"llvm.loop.vectorize.width", i32 16}
!5 = distinct !{!5, !1, !2, !6}
!6 = !{!"llvm.loop.interleave.count", i32 2}
!7 = distinct !{!7, !1, !2, !8}
!8 = !{!"llvm.loop.interleave.count", i32 8}
