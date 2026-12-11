; RUN: opt -passes=loop-vectorize -verify-each -S %s | FileCheck %s
;
; A profile-derived mean of ten is not a static loop bound. The runtime trip
; guard and pointer check must remain. The vectorizer's existing profitability
; check should still reject an estimated trip count below the minimum.

target triple = "aarch64-unknown-linux-gnu"

declare float @llvm.fma.f32(float, float, float)
declare void @llvm.pseudoprobe(i64, i64, i32, i64)

; CHECK-LABEL: define void @profile_ten(
; CHECK: %min.iters.check = icmp ult i64 %n, {{[0-9]+}}
; CHECK: vector.memcheck:
; CHECK: br i1 %found.conflict, label %scalar.ph, label %vector.ph
; CHECK: vector.body:
; CHECK: call <4 x float> @llvm.fma.v4f32(
; CHECK: scalar.ph:
; CHECK: call float @llvm.fma.f32(
define void @profile_ten(ptr %dst, ptr readonly %src, i64 %n, float %w) #0 {
entry:
  %empty = icmp sle i64 %n, 0
  br i1 %empty, label %exit, label %loop.ph

loop.ph:
  br label %loop

loop:
  %cur = phi ptr [ %src, %loop.ph ], [ %next.ptr, %loop ]
  %i = phi i64 [ 0, %loop.ph ], [ %next, %loop ]
  %next.ptr = getelementptr inbounds nuw i8, ptr %cur, i64 4
  %x = load float, ptr %cur, align 4
  %out.ptr = getelementptr inbounds nuw float, ptr %dst, i64 %i
  %y = load float, ptr %out.ptr, align 4
  %sum = call float @llvm.fma.f32(float %w, float %x, float %y)
  store float %sum, ptr %out.ptr, align 4
  call void @llvm.pseudoprobe(i64 42, i64 3, i32 0, i64 -1)
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop, !prof !0

exit:
  ret void
}

; CHECK-LABEL: define void @profile_three(
; CHECK-NOT: vector.memcheck:
; CHECK-NOT: vector.body:
; CHECK: call float @llvm.fma.f32(
; CHECK-NOT: vector.body:
; CHECK: ret void
define void @profile_three(ptr %dst, ptr readonly %src, i64 %n, float %w) #0 {
entry:
  %empty = icmp sle i64 %n, 0
  br i1 %empty, label %exit, label %loop.ph

loop.ph:
  br label %loop

loop:
  %cur = phi ptr [ %src, %loop.ph ], [ %next.ptr, %loop ]
  %i = phi i64 [ 0, %loop.ph ], [ %next, %loop ]
  %next.ptr = getelementptr inbounds nuw i8, ptr %cur, i64 4
  %x = load float, ptr %cur, align 4
  %out.ptr = getelementptr inbounds nuw float, ptr %dst, i64 %i
  %y = load float, ptr %out.ptr, align 4
  %sum = call float @llvm.fma.f32(float %w, float %x, float %y)
  store float %sum, ptr %out.ptr, align 4
  call void @llvm.pseudoprobe(i64 42, i64 3, i32 0, i64 -1)
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop, !prof !1

exit:
  ret void
}

; CHECK-LABEL: define void @bounded_ten(
; CHECK-NOT: vector.memcheck:
; CHECK-NOT: vector.body:
; CHECK: call float @llvm.fma.f32(
; CHECK-NOT: vector.body:
; CHECK: ret void
define void @bounded_ten(ptr %dst, ptr readonly %src, i64 %n, float %w) #0 {
entry:
  %bound = and i64 %n, 15
  %empty = icmp sle i64 %bound, 0
  br i1 %empty, label %exit, label %loop.ph

loop.ph:
  br label %loop

loop:
  %cur = phi ptr [ %src, %loop.ph ], [ %next.ptr, %loop ]
  %i = phi i64 [ 0, %loop.ph ], [ %next, %loop ]
  %next.ptr = getelementptr inbounds nuw i8, ptr %cur, i64 4
  %x = load float, ptr %cur, align 4
  %out.ptr = getelementptr inbounds nuw float, ptr %dst, i64 %i
  %y = load float, ptr %out.ptr, align 4
  %sum = call float @llvm.fma.f32(float %w, float %x, float %y)
  store float %sum, ptr %out.ptr, align 4
  call void @llvm.pseudoprobe(i64 42, i64 3, i32 0, i64 -1)
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %bound
  br i1 %done, label %exit, label %loop, !prof !0

exit:
  ret void
}

; CHECK-LABEL: define void @size_ten(
; CHECK-NOT: vector.memcheck:
; CHECK-NOT: vector.body:
; CHECK: call float @llvm.fma.f32(
; CHECK-NOT: vector.body:
; CHECK: ret void
define void @size_ten(ptr %dst, ptr readonly %src, i64 %n, float %w) optsize #0 {
entry:
  %empty = icmp sle i64 %n, 0
  br i1 %empty, label %exit, label %loop.ph

loop.ph:
  br label %loop

loop:
  %cur = phi ptr [ %src, %loop.ph ], [ %next.ptr, %loop ]
  %i = phi i64 [ 0, %loop.ph ], [ %next, %loop ]
  %next.ptr = getelementptr inbounds nuw i8, ptr %cur, i64 4
  %x = load float, ptr %cur, align 4
  %out.ptr = getelementptr inbounds nuw float, ptr %dst, i64 %i
  %y = load float, ptr %out.ptr, align 4
  %sum = call float @llvm.fma.f32(float %w, float %x, float %y)
  store float %sum, ptr %out.ptr, align 4
  call void @llvm.pseudoprobe(i64 42, i64 3, i32 0, i64 -1)
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop, !prof !0

exit:
  ret void
}

; CHECK-LABEL: define void @noalias_ten(
; CHECK-NOT: vector.memcheck:
; CHECK: vector.body:
; CHECK: call <4 x float> @llvm.fma.v4f32(
define void @noalias_ten(ptr noalias %dst, ptr noalias readonly %src, i64 %n, float %w) #0 {
entry:
  %empty = icmp sle i64 %n, 0
  br i1 %empty, label %exit, label %loop.ph

loop.ph:
  br label %loop

loop:
  %cur = phi ptr [ %src, %loop.ph ], [ %next.ptr, %loop ]
  %i = phi i64 [ 0, %loop.ph ], [ %next, %loop ]
  %next.ptr = getelementptr inbounds nuw i8, ptr %cur, i64 4
  %x = load float, ptr %cur, align 4
  %out.ptr = getelementptr inbounds nuw float, ptr %dst, i64 %i
  %y = load float, ptr %out.ptr, align 4
  %sum = call float @llvm.fma.f32(float %w, float %x, float %y)
  store float %sum, ptr %out.ptr, align 4
  call void @llvm.pseudoprobe(i64 42, i64 3, i32 0, i64 -1)
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop, !prof !0

exit:
  ret void
}

; CHECK-LABEL: define void @unprofiled(
; CHECK: vector.memcheck:
; CHECK: vector.body:
; CHECK: call <4 x float> @llvm.fma.v4f32(
define void @unprofiled(ptr %dst, ptr readonly %src, i64 %n, float %w) #0 {
entry:
  %empty = icmp sle i64 %n, 0
  br i1 %empty, label %exit, label %loop.ph

loop.ph:
  br label %loop

loop:
  %cur = phi ptr [ %src, %loop.ph ], [ %next.ptr, %loop ]
  %i = phi i64 [ 0, %loop.ph ], [ %next, %loop ]
  %next.ptr = getelementptr inbounds nuw i8, ptr %cur, i64 4
  %x = load float, ptr %cur, align 4
  %out.ptr = getelementptr inbounds nuw float, ptr %dst, i64 %i
  %y = load float, ptr %out.ptr, align 4
  %sum = call float @llvm.fma.f32(float %w, float %x, float %y)
  store float %sum, ptr %out.ptr, align 4
  call void @llvm.pseudoprobe(i64 42, i64 3, i32 0, i64 -1)
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Both inputs can overlap the destination. Two checks are profitable at an
; estimated trip count of nine, but not at seven.
; CHECK-LABEL: define void @two_checks_nine(
; CHECK: vector.memcheck:
; CHECK: [[OVERLAP1:%.*]] = and i1
; CHECK: [[OVERLAP2:%.*]] = and i1
; CHECK: [[CONFLICT:%.*]] = or i1 [[OVERLAP1]], [[OVERLAP2]]
; CHECK: br i1 [[CONFLICT]], label %scalar.ph, label %vector.ph
; CHECK: vector.body:
; CHECK: call <4 x float> @llvm.fma.v4f32(
; CHECK: scalar.ph:
; CHECK: call float @llvm.fma.f32(
define void @two_checks_nine(ptr %dst, ptr readonly %src1, ptr readonly %src2, i64 %n, float %w) #0 {
entry:
  %empty = icmp sle i64 %n, 0
  br i1 %empty, label %exit, label %loop.ph

loop.ph:
  br label %loop

loop:
  %j = phi i64 [ 0, %loop.ph ], [ %next, %loop ]
  %p = getelementptr inbounds float, ptr %src1, i64 %j
  %q = getelementptr inbounds float, ptr %src2, i64 %j
  %dp = getelementptr inbounds float, ptr %dst, i64 %j
  %x = load float, ptr %p, align 4
  %z = load float, ptr %q, align 4
  %y = load float, ptr %dp, align 4
  %a = call float @llvm.fma.f32(float %w, float %x, float %y)
  %b = call float @llvm.fma.f32(float %w, float %z, float %a)
  store float %b, ptr %dp, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %next = add nuw nsw i64 %j, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop, !prof !2

exit:
  ret void
}

; CHECK-LABEL: define void @two_checks_seven(
; CHECK-NOT: vector.memcheck:
; CHECK-NOT: vector.body:
; CHECK: call float @llvm.fma.f32(
; CHECK-NOT: vector.body:
; CHECK: ret void
define void @two_checks_seven(ptr %dst, ptr readonly %src1, ptr readonly %src2, i64 %n, float %w) #0 {
entry:
  %empty = icmp sle i64 %n, 0
  br i1 %empty, label %exit, label %loop.ph

loop.ph:
  br label %loop

loop:
  %j = phi i64 [ 0, %loop.ph ], [ %next, %loop ]
  %p = getelementptr inbounds float, ptr %src1, i64 %j
  %q = getelementptr inbounds float, ptr %src2, i64 %j
  %dp = getelementptr inbounds float, ptr %dst, i64 %j
  %x = load float, ptr %p, align 4
  %z = load float, ptr %q, align 4
  %y = load float, ptr %dp, align 4
  %a = call float @llvm.fma.f32(float %w, float %x, float %y)
  %b = call float @llvm.fma.f32(float %w, float %z, float %a)
  store float %b, ptr %dp, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %next = add nuw nsw i64 %j, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop, !prof !3

exit:
  ret void
}

attributes #0 = { "target-cpu"="neoverse-v2" }

!0 = !{!"branch_weights", i32 100, i32 900}
!1 = !{!"branch_weights", i32 100, i32 200}
!2 = !{!"branch_weights", i32 100, i32 800}
!3 = !{!"branch_weights", i32 100, i32 600}
