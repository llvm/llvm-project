; RUN: opt -passes=loop-simplify,loop-fusion -verify-each -disable-output \
; RUN:   -pass-remarks=loop-fusion -pass-remarks-missed=loop-fusion < %s 2>&1 \
; RUN:   | FileCheck %s

; CHECK: [nested_exact_rar]{{.*}}Loops fused
; CHECK: [different_inner_count]{{.*}}found 0 cross-loop reused values
; CHECK: [different_inner_stride]{{.*}}found 0 cross-loop reused values
; CHECK: [intervening_write]{{.*}}found 0 cross-loop reused values

; Matching outer recurrences and inner (step, backedge-taken-count) form exact
; nested read-after-read reuse so the outer loops fuse.
define void @nested_exact_rar(ptr noalias %src, ptr noalias %dst0,
                              ptr noalias %dst1) {
entry:
  br label %outer0

outer0:
  %i = phi i64 [ 0, %entry ], [ %in, %latch0 ]
  %base0 = shl nuw nsw i64 %i, 2
  br label %inner0

inner0:
  %j = phi i64 [ 0, %outer0 ], [ %jn, %inner0 ]
  %ij = add nuw nsw i64 %base0, %j
  %p0 = getelementptr inbounds i32, ptr %src, i64 %ij
  %v0 = load i32, ptr %p0, align 4
  %q0 = getelementptr inbounds i32, ptr %dst0, i64 %ij
  store i32 %v0, ptr %q0, align 4
  %jn = add nuw nsw i64 %j, 1
  %jc = icmp ult i64 %jn, 4
  br i1 %jc, label %inner0, label %latch0

latch0:
  %in = add nuw nsw i64 %i, 1
  %ic = icmp ult i64 %in, 8
  br i1 %ic, label %outer0, label %second.ph

second.ph:
  br label %outer1

outer1:
  %k = phi i64 [ 0, %second.ph ], [ %kn, %latch1 ]
  %base1 = shl nuw nsw i64 %k, 2
  br label %inner1

inner1:
  %l = phi i64 [ 0, %outer1 ], [ %ln, %inner1 ]
  %kl = add nuw nsw i64 %base1, %l
  %p1 = getelementptr inbounds i32, ptr %src, i64 %kl
  %v1 = load i32, ptr %p1, align 4
  %q1 = getelementptr inbounds i32, ptr %dst1, i64 %kl
  store i32 %v1, ptr %q1, align 4
  %ln = add nuw nsw i64 %l, 1
  %lc = icmp ult i64 %ln, 4
  br i1 %lc, label %inner1, label %latch1

latch1:
  %kn = add nuw nsw i64 %k, 1
  %kc = icmp ult i64 %kn, 8
  br i1 %kc, label %outer1, label %exit

exit:
  ret void
}

; Matching outer recurrences do not imply matching inner iteration counts.
define void @different_inner_count(ptr noalias %src, ptr noalias %dst0,
                                   ptr noalias %dst1) {
entry:
  br label %outer0

outer0:
  %i = phi i64 [ 0, %entry ], [ %in, %latch0 ]
  %base0 = shl nuw nsw i64 %i, 2
  br label %inner0

inner0:
  %j = phi i64 [ 0, %outer0 ], [ %jn, %inner0 ]
  %ij = add nuw nsw i64 %base0, %j
  %p0 = getelementptr inbounds i32, ptr %src, i64 %ij
  %v0 = load i32, ptr %p0, align 4
  %q0 = getelementptr inbounds i32, ptr %dst0, i64 %ij
  store i32 %v0, ptr %q0, align 4
  %jn = add nuw nsw i64 %j, 1
  %jc = icmp ult i64 %jn, 4
  br i1 %jc, label %inner0, label %latch0

latch0:
  %in = add nuw nsw i64 %i, 1
  %ic = icmp ult i64 %in, 8
  br i1 %ic, label %outer0, label %second.ph

second.ph:
  br label %outer1

outer1:
  %k = phi i64 [ 0, %second.ph ], [ %kn, %latch1 ]
  %base1 = shl nuw nsw i64 %k, 2
  br label %inner1

inner1:
  %l = phi i64 [ 0, %outer1 ], [ %ln, %inner1 ]
  %kl = add nuw nsw i64 %base1, %l
  %p1 = getelementptr inbounds i32, ptr %src, i64 %kl
  %v1 = load i32, ptr %p1, align 4
  %q1 = getelementptr inbounds i32, ptr %dst1, i64 %kl
  store i32 %v1, ptr %q1, align 4
  %ln = add nuw nsw i64 %l, 1
  %lc = icmp ult i64 %ln, 3
  br i1 %lc, label %inner1, label %latch1

latch1:
  %kn = add nuw nsw i64 %k, 1
  %kc = icmp ult i64 %kn, 8
  br i1 %kc, label %outer1, label %exit

exit:
  ret void
}

; Matching outer recurrences and inner counts with different inner strides are
; not exact nested RAR reuse.
define void @different_inner_stride(ptr noalias %src, ptr noalias %dst0,
                                    ptr noalias %dst1) {
entry:
  br label %outer0

outer0:
  %i = phi i64 [ 0, %entry ], [ %in, %latch0 ]
  %base0 = shl nuw nsw i64 %i, 3
  br label %inner0

inner0:
  %j = phi i64 [ 0, %outer0 ], [ %jn, %inner0 ]
  %ij = add nuw nsw i64 %base0, %j
  %p0 = getelementptr inbounds i32, ptr %src, i64 %ij
  %v0 = load i32, ptr %p0, align 4
  %q0 = getelementptr inbounds i32, ptr %dst0, i64 %ij
  store i32 %v0, ptr %q0, align 4
  %jn = add nuw nsw i64 %j, 1
  %jc = icmp ult i64 %jn, 4
  br i1 %jc, label %inner0, label %latch0

latch0:
  %in = add nuw nsw i64 %i, 1
  %ic = icmp ult i64 %in, 8
  br i1 %ic, label %outer0, label %second.ph

second.ph:
  br label %outer1

outer1:
  %k = phi i64 [ 0, %second.ph ], [ %kn, %latch1 ]
  %base1 = shl nuw nsw i64 %k, 3
  br label %inner1

inner1:
  %l = phi i64 [ 0, %outer1 ], [ %ln, %inner1 ]
  %l2 = shl nuw nsw i64 %l, 1
  %kl = add nuw nsw i64 %base1, %l2
  %p1 = getelementptr inbounds i32, ptr %src, i64 %kl
  %v1 = load i32, ptr %p1, align 4
  %q1 = getelementptr inbounds i32, ptr %dst1, i64 %kl
  store i32 %v1, ptr %q1, align 4
  %ln = add nuw nsw i64 %l, 1
  %lc = icmp ult i64 %ln, 4
  br i1 %lc, label %inner1, label %latch1

latch1:
  %kn = add nuw nsw i64 %k, 1
  %kc = icmp ult i64 %kn, 8
  br i1 %kc, label %outer1, label %exit

exit:
  ret void
}

; An aliasing write before the second load invalidates read-read reuse.
define void @intervening_write(ptr noalias %src, ptr noalias %dst0,
                               ptr noalias %dst1) {
entry:
  br label %outer0

outer0:
  %i = phi i64 [ 0, %entry ], [ %in, %latch0 ]
  %base0 = shl nuw nsw i64 %i, 2
  br label %inner0

inner0:
  %j = phi i64 [ 0, %outer0 ], [ %jn, %inner0 ]
  %ij = add nuw nsw i64 %base0, %j
  %p0 = getelementptr inbounds i32, ptr %src, i64 %ij
  %v0 = load i32, ptr %p0, align 4
  %q0 = getelementptr inbounds i32, ptr %dst0, i64 %ij
  store i32 %v0, ptr %q0, align 4
  %jn = add nuw nsw i64 %j, 1
  %jc = icmp ult i64 %jn, 4
  br i1 %jc, label %inner0, label %latch0

latch0:
  %in = add nuw nsw i64 %i, 1
  %ic = icmp ult i64 %in, 8
  br i1 %ic, label %outer0, label %second.ph

second.ph:
  br label %outer1

outer1:
  %k = phi i64 [ 0, %second.ph ], [ %kn, %latch1 ]
  %base1 = shl nuw nsw i64 %k, 2
  br label %inner1

inner1:
  %l = phi i64 [ 0, %outer1 ], [ %ln, %inner1 ]
  %kl = add nuw nsw i64 %base1, %l
  %p1 = getelementptr inbounds i32, ptr %src, i64 %kl
  store i32 0, ptr %p1, align 4
  %v1 = load i32, ptr %p1, align 4
  %q1 = getelementptr inbounds i32, ptr %dst1, i64 %kl
  store i32 %v1, ptr %q1, align 4
  %ln = add nuw nsw i64 %l, 1
  %lc = icmp ult i64 %ln, 4
  br i1 %lc, label %inner1, label %latch1

latch1:
  %kn = add nuw nsw i64 %k, 1
  %kc = icmp ult i64 %kn, 8
  br i1 %kc, label %outer1, label %exit

exit:
  ret void
}
