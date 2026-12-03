; RUN: opt -passes='print<access-info>' -memory-check-merge-threshold=2 -disable-output %s 2>&1 | FileCheck %s
; RUN: opt -passes='print<access-info>' -memory-check-merge-threshold=10000 -disable-output %s 2>&1 | FileCheck %s
; RUN: opt -mtriple=x86_64-unknown-linux-gnu -passes=loop-vectorize -force-vector-width=4 -force-vector-interleave=1 -memory-check-merge-threshold=2 -vectorize-memory-check-threshold=3 -S %s | FileCheck --check-prefix=VEC %s

; The unrelated symbolic offsets exhaust the greedy comparison budget. The
; constant-offset loads must still merge, including their upper bounds of the
; form C + 4 * %n + %src, to stay within the vectorizers memory check limit.

define void @merge_nary_add_constant_offsets(ptr %dst, ptr %src, i64 %x0, i64 %x1, i64 %n) {
; CHECK-LABEL: 'merge_nary_add_constant_offsets'
; CHECK-NEXT:    loop:
; CHECK-NEXT:      Memory dependences are safe with run-time checks
; CHECK-NEXT:      Dependences:
; CHECK-NEXT:      Run-time memory checks:
; CHECK-NEXT:      Check 0:
; CHECK-NEXT:        Comparing group GRP0:
; CHECK-NEXT:          %gd = getelementptr inbounds i32, ptr %dst, i64 %iv
; CHECK-NEXT:        Against group GRP1:
; CHECK-NEXT:          %gb0 = getelementptr inbounds i32, ptr %src, i64 %ib0
; CHECK-NEXT:      Check 1:
; CHECK-NEXT:        Comparing group GRP0:
; CHECK-NEXT:          %gd = getelementptr inbounds i32, ptr %dst, i64 %iv
; CHECK-NEXT:        Against group GRP2:
; CHECK-NEXT:          %gb1 = getelementptr inbounds i32, ptr %src, i64 %ib1
; CHECK-NEXT:      Check 2:
; CHECK-NEXT:        Comparing group GRP0:
; CHECK-NEXT:          %gd = getelementptr inbounds i32, ptr %dst, i64 %iv
; CHECK-NEXT:        Against group GRP3:
; CHECK-NEXT:          %ga0 = getelementptr inbounds i32, ptr %src, i64 %ia0
; CHECK-NEXT:          %ga1 = getelementptr inbounds i32, ptr %src, i64 %ia1
; CHECK-NEXT:          %ga2 = getelementptr inbounds i32, ptr %src, i64 %ia2
; CHECK-NEXT:          %ga3 = getelementptr inbounds i32, ptr %src, i64 %ia3
; CHECK-NEXT:      Grouped accesses:
; CHECK-NEXT:        Group GRP0:
; CHECK-NEXT:          (Low: %dst High: ((4 * %n) + %dst))
; CHECK-NEXT:            Member: {%dst,+,4}<nuw><%loop>
; CHECK-NEXT:        Group GRP1:
; CHECK-NEXT:          (Low: ((4 * %x0) + %src) High: ((4 * %x0) + (4 * %n) + %src))
; CHECK-NEXT:            Member: {((4 * %x0) + %src),+,4}<%loop>
; CHECK-NEXT:        Group GRP2:
; CHECK-NEXT:          (Low: ((4 * %x1) + %src) High: ((4 * %x1) + (4 * %n) + %src))
; CHECK-NEXT:            Member: {((4 * %x1) + %src),+,4}<%loop>
; CHECK-NEXT:        Group GRP3:
; CHECK-NEXT:          (Low: (4 + %src)<nuw> High: (16 + (4 * %n) + %src))
; CHECK-NEXT:            Member: {(4 + %src)<nuw>,+,4}<nuw><%loop>
; CHECK-NEXT:            Member: {(8 + %src)<nuw>,+,4}<nuw><%loop>
; CHECK-NEXT:            Member: {(12 + %src)<nuw>,+,4}<nuw><%loop>
; CHECK-NEXT:            Member: {(16 + %src)<nuw>,+,4}<nuw><%loop>
; CHECK-EMPTY:
; CHECK-NEXT:      Non vectorizable stores to invariant address were not found in loop.
; CHECK-NEXT:      SCEV assumptions:
; CHECK-EMPTY:
; CHECK-NEXT:      Expressions re-written:
;
; VEC-LABEL: define void @merge_nary_add_constant_offsets(
; VEC: vector.body:
; VEC: load <4 x i32>
; VEC: store <4 x i32>
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %ib0 = add i64 %iv, %x0
  %gb0 = getelementptr inbounds i32, ptr %src, i64 %ib0
  %lb0 = load i32, ptr %gb0, align 4
  %ib1 = add i64 %iv, %x1
  %gb1 = getelementptr inbounds i32, ptr %src, i64 %ib1
  %lb1 = load i32, ptr %gb1, align 4
  %ia0 = add nuw nsw i64 %iv, 1
  %ga0 = getelementptr inbounds i32, ptr %src, i64 %ia0
  %la0 = load i32, ptr %ga0, align 4
  %ia1 = add nuw nsw i64 %iv, 2
  %ga1 = getelementptr inbounds i32, ptr %src, i64 %ia1
  %la1 = load i32, ptr %ga1, align 4
  %ia2 = add nuw nsw i64 %iv, 3
  %ga2 = getelementptr inbounds i32, ptr %src, i64 %ia2
  %la2 = load i32, ptr %ga2, align 4
  %ia3 = add nuw nsw i64 %iv, 4
  %ga3 = getelementptr inbounds i32, ptr %src, i64 %ia3
  %la3 = load i32, ptr %ga3, align 4
  %s0 = add i32 %lb0, %lb1
  %s1 = add i32 %s0, %la0
  %s2 = add i32 %s1, %la1
  %s3 = add i32 %s2, %la2
  %s4 = add i32 %s3, %la3
  %gd = getelementptr inbounds i32, ptr %dst, i64 %iv
  store i32 %s4, ptr %gd, align 4
  %iv.next = add nuw nsw i64 %iv, 1
  %ec = icmp eq i64 %iv.next, %n
  br i1 %ec, label %exit, label %loop

exit:
  ret void
}
