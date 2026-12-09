; RUN: llc -mtriple=hexagon -O2 < %s | FileCheck %s

; Test that hardware loops are generated for loops with non-power-of-two strides.
; The induction variable bump is 3, which is not a power of 2. We should
; generate a magic number multiplication for the division.

; CHECK-LABEL: test_stride_3:
; CHECK: mpyu
; CHECK: loop0

define void @test_stride_3(ptr nocapture %a, i32 %n) {
entry:
  %cmp8 = icmp sgt i32 %n, 0
  br i1 %cmp8, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  ret void

for.body:                                         ; preds = %for.body.preheader, %for.body
  %i.09 = phi i32 [ %add, %for.body ], [ 0, %for.body.preheader ]
  %arrayidx = getelementptr inbounds i32, ptr %a, i32 %i.09
  store i32 0, ptr %arrayidx, align 4
  %add = add nuw nsw i32 %i.09, 3
  %cmp = icmp slt i32 %add, %n
  br i1 %cmp, label %for.body, label %for.cond.cleanup
}

; Test that hardware loops are generated for loops with non-power-of-two strides.
; The induction variable bump is 7, which is not a power of 2.

; CHECK-LABEL: test_stride_7:
; CHECK: mpyu
; CHECK: loop0

define void @test_stride_7(ptr nocapture %a, i32 %n) {
entry:
  %cmp8 = icmp sgt i32 %n, 0
  br i1 %cmp8, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  ret void

for.body:                                         ; preds = %for.body.preheader, %for.body
  %i.09 = phi i32 [ %add, %for.body ], [ 0, %for.body.preheader ]
  %arrayidx = getelementptr inbounds i32, ptr %a, i32 %i.09
  store i32 0, ptr %arrayidx, align 4
  %add = add nuw nsw i32 %i.09, 7
  %cmp = icmp slt i32 %add, %n
  br i1 %cmp, label %for.body, label %for.cond.cleanup
}

; Test even non-power-of-two stride. Stride 6 is even and would trigger the
; PreShift optimization in UnsignedDivisionByConstantInfo if
; AllowEvenDivisorOptimization were enabled. We pass false to avoid that path.

; CHECK-LABEL: test_stride_6:
; CHECK: mpyu
; CHECK: loop0

define void @test_stride_6(ptr nocapture %a, i32 %n) {
entry:
  %cmp8 = icmp sgt i32 %n, 0
  br i1 %cmp8, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:                               ; preds = %entry
  br label %for.body

for.cond.cleanup:                                 ; preds = %for.body, %entry
  ret void

for.body:                                         ; preds = %for.body.preheader, %for.body
  %i.09 = phi i32 [ %add, %for.body ], [ 0, %for.body.preheader ]
  %arrayidx = getelementptr inbounds i32, ptr %a, i32 %i.09
  store i32 0, ptr %arrayidx, align 4
  %add = add nuw nsw i32 %i.09, 6
  %cmp = icmp slt i32 %add, %n
  br i1 %cmp, label %for.body, label %for.cond.cleanup
}
