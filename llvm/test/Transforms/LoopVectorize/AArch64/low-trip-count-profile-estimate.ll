; RUN: opt -passes=loop-vectorize -S %s | FileCheck %s --check-prefixes=CHECK,FALLBACK
; RUN: opt -passes=loop-vectorize -vectorizer-min-trip-count-epilogue-fallback=false -S %s | FileCheck %s --check-prefixes=CHECK,NOFALLBACK

; Loops with a trip count below -vectorizer-min-trip-count are vectorized only
; without an epilogue. When the trip count is only a profile estimate, it is an
; average over all executions, so if the tail cannot be folded, fall back to
; vectorizing with an epilogue and let isOutsideLoopWorkProfitable weigh the
; overheads against the estimate. The pseudo probes make folding the tail by
; masking illegal, as in -fpseudo-probe-for-profiling builds.

target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"

; Runtime trip count, profile estimate 10, needs runtime alias checks and an
; epilogue.
; CHECK-LABEL: @profile_tc10(
; FALLBACK:     vector.memcheck:
; FALLBACK:     vector.body:
; FALLBACK:       call <4 x float> @llvm.fma.v4f32(
; NOFALLBACK-NOT: vector.body:
define void @profile_tc10(ptr %dst, ptr %src, float %w, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = getelementptr inbounds float, ptr %src, i64 %i
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %a = load float, ptr %s, align 4
  %b = load float, ptr %d, align 4
  %f = call float @llvm.fma.f32(float %w, float %a, float %b)
  store float %f, ptr %d, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop, !prof !0

exit:
  ret void
}

; A constant upper bound at or above the threshold doesn't make the trip count
; small; only the profile estimate does.
; CHECK-LABEL: @profile_tc10_max1000(
; FALLBACK:     vector.memcheck:
; FALLBACK:     vector.body:
; NOFALLBACK-NOT: vector.body:
define void @profile_tc10_max1000(ptr %dst, ptr %src, float %w, i64 %n) {
entry:
  %bound = call i64 @llvm.umin.i64(i64 %n, i64 1000)
  %guard = icmp eq i64 %bound, 0
  br i1 %guard, label %exit, label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = getelementptr inbounds float, ptr %src, i64 %i
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %a = load float, ptr %s, align 4
  %b = load float, ptr %d, align 4
  %f = call float @llvm.fma.f32(float %w, float %a, float %b)
  store float %f, ptr %d, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %bound
  br i1 %ec, label %exit, label %loop, !prof !0

exit:
  ret void
}

; A constant upper bound of 10 is known at compile time, so the trip count is
; not just an estimate and the loop still must not need an epilogue.
; CHECK-LABEL: @static_max_tc10(
; CHECK-NOT:   vector.body:
define void @static_max_tc10(ptr %dst, ptr %src, float %w, i64 %n) {
entry:
  %bound = call i64 @llvm.umin.i64(i64 %n, i64 10)
  %guard = icmp eq i64 %bound, 0
  br i1 %guard, label %exit, label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = getelementptr inbounds float, ptr %src, i64 %i
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %a = load float, ptr %s, align 4
  %b = load float, ptr %d, align 4
  %f = call float @llvm.fma.f32(float %w, float %a, float %b)
  store float %f, ptr %d, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %bound
  br i1 %ec, label %exit, label %loop, !prof !0

exit:
  ret void
}

; OptForSize keeps rejecting runtime checks.
; CHECK-LABEL: @profile_tc10_optsize(
; CHECK-NOT:   vector.body:
define void @profile_tc10_optsize(ptr %dst, ptr %src, float %w, i64 %n) optsize {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = getelementptr inbounds float, ptr %src, i64 %i
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %a = load float, ptr %s, align 4
  %b = load float, ptr %d, align 4
  %f = call float @llvm.fma.f32(float %w, float %a, float %b)
  store float %f, ptr %d, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop, !prof !0

exit:
  ret void
}

; A profile estimate of 2 does not pay for the runtime checks.
; CHECK-LABEL: @profile_tc2(
; CHECK-NOT:   vector.body:
define void @profile_tc2(ptr %dst, ptr %src, float %w, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = getelementptr inbounds float, ptr %src, i64 %i
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %a = load float, ptr %s, align 4
  %b = load float, ptr %d, align 4
  %f = call float @llvm.fma.f32(float %w, float %a, float %b)
  store float %f, ptr %d, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop, !prof !1

exit:
  ret void
}

; Without runtime checks, a profile estimate of 2 still never reaches the
; vector loop.
; CHECK-LABEL: @profile_tc2_nochecks(
; CHECK-NOT:   vector.body:
define void @profile_tc2_nochecks(ptr %dst, float %w, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %b = load float, ptr %d, align 4
  %f = fmul float %w, %b
  store float %f, ptr %d, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop, !prof !1

exit:
  ret void
}

; The fallback still respects the target's minimum trip count for folding the
; tail (5 for SVE): a profile estimate of 5 is not vectorized, even without
; runtime checks.
; CHECK-LABEL: @profile_tc5_sve(
; CHECK-NOT:   vector.body:
define void @profile_tc5_sve(ptr noalias %dst, ptr noalias %src, float %w, i64 %n) #0 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = getelementptr inbounds float, ptr %src, i64 %i
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %a = load float, ptr %s, align 4
  %b = load float, ptr %d, align 4
  %f = call float @llvm.fma.f32(float %w, float %a, float %b)
  store float %f, ptr %d, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop, !prof !2

exit:
  ret void
}

; Just above the target's minimum, the loop falls back to an epilogue.
; CHECK-LABEL: @profile_tc6_sve(
; FALLBACK:     vector.body:
; FALLBACK:       call <4 x float> @llvm.fma.v4f32(
; NOFALLBACK-NOT: vector.body:
define void @profile_tc6_sve(ptr noalias %dst, ptr noalias %src, float %w, i64 %n) #0 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = getelementptr inbounds float, ptr %src, i64 %i
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %a = load float, ptr %s, align 4
  %b = load float, ptr %d, align 4
  %f = call float @llvm.fma.f32(float %w, float %a, float %b)
  store float %f, ptr %d, align 4
  call void @llvm.pseudoprobe(i64 42, i64 1, i32 0, i64 -1)
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop, !prof !3

exit:
  ret void
}

; Without the probe and with SVE, the tail is folded by masking as before, with
; runtime checks; there is no fallback to an epilogue.
; CHECK-LABEL: @profile_tc10_noprobe_sve(
; CHECK:       vector.memcheck:
; CHECK:       vector.body:
; CHECK:         call <vscale x 4 x float> @llvm.masked.load.nxv4f32.p0(
; CHECK:         call <vscale x 4 x float> @llvm.fma.nxv4f32(
define void @profile_tc10_noprobe_sve(ptr %dst, ptr %src, float %w, i64 %n) #0 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = getelementptr inbounds float, ptr %src, i64 %i
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %a = load float, ptr %s, align 4
  %b = load float, ptr %d, align 4
  %f = call float @llvm.fma.f32(float %w, float %a, float %b)
  store float %f, ptr %d, align 4
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop, !prof !0

exit:
  ret void
}

; Without the probe, folding the tail by masking is legal, so there is no
; fallback; on NEON the cost model then rejects the masked loop.
; TODO: Fall back to an epilogue when the tail-folded plan is unprofitable.
; CHECK-LABEL: @profile_tc10_noprobe(
; CHECK-NOT:   vector.body:
define void @profile_tc10_noprobe(ptr %dst, ptr %src, float %w, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = getelementptr inbounds float, ptr %src, i64 %i
  %d = getelementptr inbounds float, ptr %dst, i64 %i
  %a = load float, ptr %s, align 4
  %b = load float, ptr %d, align 4
  %f = call float @llvm.fma.f32(float %w, float %a, float %b)
  store float %f, ptr %d, align 4
  %i.next = add nuw nsw i64 %i, 1
  %ec = icmp eq i64 %i.next, %n
  br i1 %ec, label %exit, label %loop, !prof !0

exit:
  ret void
}

attributes #0 = { vscale_range(1,16) "target-features"="+sve" }

!0 = !{!"branch_weights", i32 1, i32 9}
!1 = !{!"branch_weights", i32 1, i32 1}
!2 = !{!"branch_weights", i32 1, i32 4}
!3 = !{!"branch_weights", i32 1, i32 5}
