; RUN: opt -passes=loop-vectorize -mtriple=aarch64 -force-vector-width=4 \
; RUN:     -force-vector-interleave=8 -vectorizer-min-trip-count=0 -pass-remarks=loop-vectorize \
; RUN:     -pass-remarks-analysis=loop-vectorize -disable-output %s 2>&1 | FileCheck %s

; Trip count is at most 15 via the constant max backedge-taken count.
; CHECK: remark: {{.*}} vectorized loop (vectorization width: 4, interleaved count: 8)
; CHECK-NOT: remark: {{.*}} Created vector loop never executes
define void @tc_at_most_15(ptr align 16 dereferenceable(4096) %dst, i64 %n) {
entry:
  %n.trunc = trunc i64 %n to i4
  %tc = zext i4 %n.trunc to i64
  %tc.trunc = trunc i64 %tc to i8
  %guard = icmp ne i64 %tc, 0
  br i1 %guard, label %loop.ph, label %guard.exit

loop.ph:
  br label %loop.header

loop.header:
  %iv = phi i8 [ 0, %loop.ph ], [ %iv.next, %loop.latch ]
  %iv.ext = zext i8 %iv to i64
  %early.ec = icmp eq i8 %iv, 100
  br i1 %early.ec, label %early.exit, label %loop.body

loop.body:
  %add = add i8 %iv, 3
  %gep.dst = getelementptr i8, ptr %dst, i64 %iv.ext
  store i8 %add, ptr %gep.dst
  br label %loop.latch

loop.latch:
  %iv.next = add i8 %iv, 1
  %ec = icmp ne i8 %iv.next, %tc.trunc
  br i1 %ec, label %loop.header, label %exit

exit:
  ret void

early.exit:
  ret void

guard.exit:
  ret void
}
