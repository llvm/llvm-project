; REQUIRES: asserts

; RUN: opt -S -p loop-vectorize -mattr=+sve -force-vector-width=16 \
; RUN: -epilogue-tail-folding-policy=prefer-fold-tail \
; RUN: -epilogue-vectorization-force-VF=8 --disable-output \
; RUN: -debug-only=loop-vectorize -pass-remarks-analysis=loop-vectorize \
; RUN: %s 2>&1 | FileCheck %s

; RUN: opt -S -p loop-vectorize -mattr=+sve -debug-only=loop-vectorize \
; RUN: --disable-output -epilogue-tail-folding-policy=prefer-fold-tail \
; RUN: -force-vector-width=4 -epilogue-vectorization-force-VF="vscale x 2" \
; RUN: -pass-remarks-analysis=loop-vectorize \
; RUN: %s 2>&1 | FileCheck %s --check-prefix=CHECK-FX-VS

; RUN: opt -S -p loop-vectorize -mattr=+sve -debug-only=loop-vectorize \
; RUN: -epilogue-tail-folding-policy=prefer-fold-tail --disable-output \
; RUN: -force-vector-width="vscale x 4" \
; RUN: -epilogue-vectorization-force-VF="vscale x 2" \
; RUN: -pass-remarks-analysis=loop-vectorize \
; RUN: < %s 2>&1 | FileCheck %s --check-prefix=CHECK-INVALID-COSTS

target triple = "aarch64-linux-gnu"

define void @uniform_load_store_no_mask(ptr %s, ptr %cfg, i64 %n) {
; CHECK-LABEL: Checking a loop in 'uniform_load_store_no_mask'
; CHECK: LV: epilogue tail-folding is enabled
; CHECK: remark: <unknown>:0:0: Tail-folded epilogue has no active-lane-mask exit, so it may not terminate, can't apply tail-folded epilogue
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %base = load i32, ptr %cfg, align 4
  %next = add nsw i32 %base, 1
  store i32 %next, ptr %s, align 4
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}

define void @test_epilogue_tf(ptr %A, i64 %n, i32 %val) {
; CHECK-FX-VS-LABEL: Checking a loop in 'test_epilogue_tf'
; CHECK-FX-VS: LV: epilogue tail-folding is enabled
; CHECK-FX-VS: remark: <unknown>:0:0: EpilogueVF ignored because it may be larger than the maximal safe VF
; CHECK-FX-VS-NOT: LV: Tail-folded epilogue VPlan is created
;
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %arrayidx = getelementptr inbounds i32, ptr %A, i64 %iv
  store i32 %val, ptr %arrayidx, align 4
  %iv.next = add nuw nsw i64 %iv, 1
  %exitcond = icmp ne i64 %iv.next, %n
  br i1 %exitcond, label %loop, label %exit

exit:
  ret void
}

define float @fmaxnum(ptr %src, i64 %n) {
; CHECK-LABEL: Checking a loop in 'fmaxnum'
; CHECK: LV: epilogue tail-folding is enabled
; CHECK: remark: <unknown>:0:0: Failed to build tail-folded epilogue VPlan
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %red = phi float [ -1.000000e+03, %entry ], [ %max, %loop ]
  %gep = getelementptr inbounds float, ptr %src, i64 %iv
  %load = load float, ptr %gep, align 4
  %max = call float @llvm.maxnum.f32(float %red, float %load)
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret float %max
}

define void @vec_sin(ptr noalias nocapture %dst, ptr noalias nocapture readonly %src, i64 %n) {
; CHECK-INVALID-COSTS-LABEL: Checking a loop in 'vec_sin'
; CHECK-INVALID-COSTS: LV: epilogue tail-folding is enabled
; CHECK-INVALID-COSTS: remark: <unknown>:0:0: This case of epilogue loop can't be tail-folded - Invalid costs
; CHECK-INVALID-COSTS-NOT: LV: Tail-folded epilogue VPlan is created
;
entry:
  br label %loop

loop:
  %iv = phi i64 [ %iv.next, %loop ], [ 0, %entry ]
  %arrayidx = getelementptr inbounds float, ptr %src, i64 %iv
  %ld = load float, ptr %arrayidx, align 4
  %sin = tail call fast float @llvm.sin.f32(float %ld) #0
  %arrayidx1 = getelementptr inbounds float, ptr %dst, i64 %iv
  store float %sin, ptr %arrayidx1, align 4
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}

declare <vscale x 4 x float> @sin_vec_nxv4f32(<vscale x 4 x float>)

attributes #0 = { "vector-function-abi-variant"="_ZGVsNxv_llvm.sin.f32(sin_vec_nxv4f32)" }
