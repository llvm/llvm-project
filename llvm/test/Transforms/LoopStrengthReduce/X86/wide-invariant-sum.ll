; RUN: opt -passes=loop-reduce -verify-each -S < %s | FileCheck %s
; RUN: %if asserts %{ opt -passes=loop-reduce -debug-only=loop-reduce -disable-output < %s 2>&1 | FileCheck %s --check-prefix=GEN %}

target triple = "x86_64-unknown-linux-gnu"

; With 17 operands (including the pointer and recurrence), the first split
; advances the depth from 0 to 2. At depth 2, allow splitting off the pointer
; but avoid building a new recurrence for every pair of invariant addends.
; GEN-LABEL: After generating reuse formulae:
; GEN: LSR Use: Kind=Address
; GEN: reg(%a{{[0-9]+}}) + 1*reg({
; GEN-NOT: reg(%a{{[0-9]+}}) + reg(%a{{[0-9]+}})
; GEN: reg(%a{{[0-9]+}}) + reg(%p) + 1*reg({
; GEN-NOT: reg(%a{{[0-9]+}}) + reg(%a{{[0-9]+}})
; GEN-LABEL: Filtering for use
;
; CHECK-LABEL: @wide(
; CHECK: [[BASE:%.*]] = getelementptr i8, ptr %p, i64
; CHECK: loop:
; CHECK-NEXT: %i = phi i64
; CHECK-NEXT: %scaled = shl i64 %i, 3
; CHECK-NEXT: [[ADDR:%.*]] = getelementptr i8, ptr [[BASE]], i64 %scaled
; CHECK-NEXT: store volatile i8 1, ptr [[ADDR]]
define void @wide(ptr %p, i64 %n, i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4,
                  i64 %a5, i64 %a6, i64 %a7, i64 %a8, i64 %a9,
                  i64 %a10, i64 %a11, i64 %a12, i64 %a13, i64 %a14) {
entry:
  %s1 = add i64 %a0, %a1
  %s2 = add i64 %s1, %a2
  %s3 = add i64 %s2, %a3
  %s4 = add i64 %s3, %a4
  %s5 = add i64 %s4, %a5
  %s6 = add i64 %s5, %a6
  %s7 = add i64 %s6, %a7
  %s8 = add i64 %s7, %a8
  %s9 = add i64 %s8, %a9
  %s10 = add i64 %s9, %a10
  %s11 = add i64 %s10, %a11
  %s12 = add i64 %s11, %a12
  %s13 = add i64 %s12, %a13
  %base = add i64 %s13, %a14
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %scaled = shl i64 %i, 3
  %offset = add i64 %base, %scaled
  %address = getelementptr i8, ptr %p, i64 %offset
  store volatile i8 1, ptr %address
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %exit

exit:
  ret void
}

; A small sum must still support combining the invariant terms and
; reusing the countdown IV instead of introducing a second PHI.
; CHECK-LABEL: @countdown(
; CHECK: [[BASE:%.*]] = getelementptr i8, ptr %p, i64 %a0
; CHECK: loop:
; CHECK-NEXT: %i = phi i64
; CHECK-NEXT: [[INDEX:%.*]] = shl i64 %i, 2
; CHECK-NEXT: [[ADDR:%.*]] = getelementptr i8, ptr [[BASE]], i64 [[INDEX]]
; CHECK-NEXT: store volatile i8 1, ptr [[ADDR]]
define void @countdown(ptr %p, i64 %len, i64 %a0) {
entry:
  br label %loop

loop:
  %i = phi i64 [ %len, %entry ], [ %next, %loop ]
  %scaled = mul i64 %i, 4
  %s0 = add i64 %scaled, %a0
  %addr = getelementptr i8, ptr %p, i64 %s0
  store volatile i8 1, ptr %addr
  %next = add nsw i64 %i, -1
  %more = icmp ne i64 %next, 0
  br i1 %more, label %loop, label %exit

exit:
  ret void
}
