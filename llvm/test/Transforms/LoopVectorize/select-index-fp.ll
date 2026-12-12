; NOTE: Do not autogenerate. Check the value comparison and index reduction.
; RUN: opt -passes=loop-vectorize -force-vector-width=4 \
; RUN:   -force-vector-interleave=1 -S %s | FileCheck %s

define i64 @argmin_select(ptr %src, i64 %n, float %start) {
; CHECK-LABEL: define i64 @argmin_select(
; CHECK: middle.block:
; CHECK: [[MIN:%.*]] = call float @llvm.vector.reduce.fmin.v4f32(
; CHECK: fcmp oeq <4 x float>
; CHECK: call i64 @llvm.vector.reduce.umin.v4i64(
; CHECK: fcmp oeq float [[MIN]], %start
entry:
  %nonempty = icmp sgt i64 %n, 0
  br i1 %nonempty, label %loop, label %exit

loop:
  %iv = phi i64 [ %n, %entry ], [ %iv.next, %loop ]
  %min.idx = phi i64 [ -1, %entry ], [ %min.idx.next, %loop ]
  %min.val = phi float [ %start, %entry ], [ %min.val.next, %loop ]
  %iv.next = add nsw i64 %iv, -1
  %gep = getelementptr float, ptr %src, i64 %iv.next
  %value = load float, ptr %gep
  %cmp = fcmp nnan nsz olt float %value, %min.val
  %min.val.next = select i1 %cmp, float %value, float %min.val
  %min.idx.next = select i1 %cmp, i64 %iv.next, i64 %min.idx
  %done = icmp eq i64 %iv.next, 0
  br i1 %done, label %exit, label %loop

exit:
  %res = phi i64 [ -1, %entry ], [ %min.idx.next, %loop ]
  ret i64 %res
}

define i64 @argmax_intrinsic(ptr %src, i64 %n, float %start) {
; CHECK-LABEL: define i64 @argmax_intrinsic(
; CHECK: middle.block:
; CHECK: [[MAX:%.*]] = call float @llvm.vector.reduce.fmax.v4f32(
; CHECK: fcmp oeq <4 x float>
; CHECK: call i64 @llvm.vector.reduce.umin.v4i64(
; CHECK: fcmp oeq float [[MAX]], %start
entry:
  %nonempty = icmp sgt i64 %n, 0
  br i1 %nonempty, label %loop, label %exit

loop:
  %iv = phi i64 [ %n, %entry ], [ %iv.next, %loop ]
  %max.idx = phi i64 [ -1, %entry ], [ %max.idx.next, %loop ]
  %max.val = phi float [ %start, %entry ], [ %max.val.next, %loop ]
  %iv.next = add nsw i64 %iv, -1
  %gep = getelementptr float, ptr %src, i64 %iv.next
  %value = load float, ptr %gep
  %cmp = fcmp nnan nsz ogt float %value, %max.val
  %max.val.next = call nnan nsz float @llvm.maxnum.f32(float %value,
                                                       float %max.val)
  %max.idx.next = select i1 %cmp, i64 %iv.next, i64 %max.idx
  %done = icmp eq i64 %iv.next, 0
  br i1 %done, label %exit, label %loop

exit:
  %res = phi i64 [ -1, %entry ], [ %max.idx.next, %loop ]
  ret i64 %res
}

define i64 @argmin_may_have_nan(ptr %src, i64 %n, float %start) {
; CHECK-LABEL: define i64 @argmin_may_have_nan(
; CHECK-NOT: vector.body:
; CHECK: ret i64
entry:
  %nonempty = icmp sgt i64 %n, 0
  br i1 %nonempty, label %loop, label %exit

loop:
  %iv = phi i64 [ %n, %entry ], [ %iv.next, %loop ]
  %min.idx = phi i64 [ -1, %entry ], [ %min.idx.next, %loop ]
  %min.val = phi float [ %start, %entry ], [ %min.val.next, %loop ]
  %iv.next = add nsw i64 %iv, -1
  %gep = getelementptr float, ptr %src, i64 %iv.next
  %value = load float, ptr %gep
  %cmp = fcmp nsz olt float %value, %min.val
  %min.val.next = select i1 %cmp, float %value, float %min.val
  %min.idx.next = select i1 %cmp, i64 %iv.next, i64 %min.idx
  %done = icmp eq i64 %iv.next, 0
  br i1 %done, label %exit, label %loop

exit:
  %res = phi i64 [ -1, %entry ], [ %min.idx.next, %loop ]
  ret i64 %res
}

; The signed index can cross zero, and ScalarEvolution only knows that it
; cannot wrap back to its starting value.
define i64 @argmin_no_sentinel(ptr %src, i32 %start, float %initial,
                              i64 %count) {
; CHECK-LABEL: define i64 @argmin_no_sentinel(
; CHECK: middle.block:
; CHECK: [[MIN:%.*]] = call float @llvm.vector.reduce.fmin.v4f32(
; CHECK: fcmp oeq <4 x float>
; CHECK: call i64 @llvm.vector.reduce.umin.v4i64(
; CHECK: fcmp oeq float [[MIN]], %initial
entry:
  %start.ext = sext i32 %start to i64
  br label %loop

loop:
  %iv = phi i64 [ %start.ext, %entry ], [ %iv.next, %loop ]
  %left = phi i64 [ %count, %entry ], [ %left.next, %loop ]
  %min.idx = phi i64 [ %start.ext, %entry ], [ %min.idx.next, %loop ]
  %min.val = phi float [ %initial, %entry ], [ %min.val.next, %loop ]
  %iv.next = add nsw i64 %iv, -1
  %gep = getelementptr float, ptr %src, i64 %iv.next
  %value = load float, ptr %gep
  %cmp = fcmp nnan nsz olt float %value, %min.val
  %min.val.next = select i1 %cmp, float %value, float %min.val
  %min.idx.next = select i1 %cmp, i64 %iv.next, i64 %min.idx
  %left.next = add nsw i64 %left, -1
  %again = icmp sgt i64 %left, 1
  br i1 %again, label %loop, label %exit

exit:
  ret i64 %min.idx.next
}
