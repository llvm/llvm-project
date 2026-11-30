; REQUIRES: asserts
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -force-vector-width=1 -enable-vplan-basic-slp -debug-only=loop-vectorize -disable-output < %s 2>&1 | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; A packed plan's VPInstructions print the width they were packed at, and a
; shuffle prints its mask: without either, the shuffle that widens %v0 and %v1
; to the four stored lanes would read as a copy of its operand.

; CHECK: EMIT vp<[[SHUF:%.+]]> = shufflevector ir<%v0> mask [0, 0, 1, 0] (width 4)
; CHECK: WIDEN store ir<%b0>, vp<[[SHUF]]>, align 16 (width 4)

define void @repeat_lane(ptr noalias %a, ptr noalias %b, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %o = shl nsw i64 %i, 2
  %o1 = or disjoint i64 %o, 1
  %o2 = or disjoint i64 %o, 2
  %o3 = or disjoint i64 %o, 3
  %a0 = getelementptr inbounds i32, ptr %a, i64 %o
  %a1 = getelementptr inbounds i32, ptr %a, i64 %o1
  %v0 = load i32, ptr %a0, align 8
  %v1 = load i32, ptr %a1, align 4
  %b0 = getelementptr inbounds i32, ptr %b, i64 %o
  %b1 = getelementptr inbounds i32, ptr %b, i64 %o1
  %b2 = getelementptr inbounds i32, ptr %b, i64 %o2
  %b3 = getelementptr inbounds i32, ptr %b, i64 %o3
  store i32 %v0, ptr %b0, align 16
  store i32 %v0, ptr %b1, align 4
  store i32 %v1, ptr %b2, align 8
  store i32 %v0, ptr %b3, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; A gather prints its width too.

; CHECK: EMIT vp<{{%.+}}> = buildvector ir<%x>, ir<%y> (width 2)

define void @gather(ptr noalias %a, ptr noalias %b, i32 %x, i32 %y, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %o = shl nsw i64 %i, 1
  %o1 = or disjoint i64 %o, 1
  %a0 = getelementptr inbounds i32, ptr %a, i64 %o
  %a1 = getelementptr inbounds i32, ptr %a, i64 %o1
  %v0 = load i32, ptr %a0, align 8
  %v1 = load i32, ptr %a1, align 4
  %m0 = mul i32 %v0, %x
  %m1 = mul i32 %v1, %y
  %b0 = getelementptr inbounds i32, ptr %b, i64 %o
  %b1 = getelementptr inbounds i32, ptr %b, i64 %o1
  store i32 %m0, ptr %b0, align 8
  store i32 %m1, ptr %b1, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
