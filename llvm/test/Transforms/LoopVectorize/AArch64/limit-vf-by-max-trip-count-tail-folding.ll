; RUN: opt -passes=loop-vectorize -mtriple=arm64-apple-macosx -mcpu=apple-m1 \
; RUN:     -tail-folding-policy=prefer-fold-tail \
; RUN:     -pass-remarks=loop-vectorize -pass-remarks-analysis=loop-vectorize \
; RUN:     -disable-output %s 2>&1 | FileCheck %s

; Trip count is at most 8 with %stride == 1, the early exit prevents folding
; the tail.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 16, interleaved count: 4)
; CHECK-NEXT: remark: {{.*}} Created vector loop never executes due to insufficient trip count.
define void @cannot_fold_tail(ptr noalias %dst, ptr noalias %src, i64 %stride) {
entry:
  %n = shl i64 %stride, 3
  br label %loop.header

loop.header:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop.latch ]
  %idx = mul i64 %iv, %stride
  %gep.src = getelementptr i8, ptr %src, i64 %idx
  %l = load i8, ptr %gep.src, align 1
  %early.ec = icmp eq i64 %iv, 1000
  br i1 %early.ec, label %exit, label %loop.latch

loop.latch:
  %gep.dst = getelementptr i8, ptr %dst, i64 %iv
  store i8 %l, ptr %gep.dst, align 1
  %iv.next = add nsw i64 %iv, 1
  %ec = icmp slt i64 %iv.next, %n
  br i1 %ec, label %loop.header, label %exit

exit:
  ret void
}
