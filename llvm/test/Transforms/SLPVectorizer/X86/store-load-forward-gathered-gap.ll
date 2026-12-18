; RUN: opt -passes=slp-vectorizer -S -mtriple=x86_64-- -mcpu=znver5 < %s | FileCheck %s
;
; The store touches only the masked-out lane. Reordered users trigger
; gathered-load vectorization. Check the profitability decision independently
; of final scheduling.
; CHECK-LABEL: define void @gathered_gap(
; CHECK: @llvm.masked.load.v5i32
; CHECK: store <4 x i32>
; CHECK: ret void

define void @gathered_gap(ptr noalias %A, ptr noalias %B, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p0 = getelementptr inbounds i32, ptr %A, i64 %i
  %i1 = add i64 %i, 1
  %i2 = add i64 %i, 2
  %i3 = add i64 %i, 3
  %i4 = add i64 %i, 4
  %p1 = getelementptr inbounds i32, ptr %A, i64 %i1
  %p2 = getelementptr inbounds i32, ptr %A, i64 %i2
  %p4 = getelementptr inbounds i32, ptr %A, i64 %i4
  %l0 = load i32, ptr %p0, align 4
  %l1 = load i32, ptr %p1, align 4
  %l2 = load i32, ptr %p2, align 4
  %s3 = getelementptr inbounds i32, ptr %A, i64 %i3
  store i32 7, ptr %s3, align 4
  %l4 = load i32, ptr %p4, align 4
  %o0 = getelementptr inbounds i32, ptr %B, i64 %i
  %r0 = add i32 %l4, 1
  store i32 %r0, ptr %o0, align 4
  %o1 = getelementptr inbounds i32, ptr %B, i64 %i1
  %r1 = add i32 %l0, 2
  store i32 %r1, ptr %o1, align 4
  %o2 = getelementptr inbounds i32, ptr %B, i64 %i2
  %r2 = add i32 %l2, 3
  store i32 %r2, ptr %o2, align 4
  %o3 = getelementptr inbounds i32, ptr %B, i64 %i3
  %r3 = add i32 %l1, 4
  store i32 %r3, ptr %o3, align 4
  %i.next = add nuw nsw i64 %i, 32
  %cmp = icmp slt i64 %i.next, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}
