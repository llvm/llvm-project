; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -force-vector-width=1 -enable-vplan-basic-slp -vplan-verify-each -S < %s | FileCheck %s
; At the default width the widened plan wins on cost, so there is nothing to
; match there -- but the packed plan is still built and verified, which is where
; the misplaced extract used to be caught.
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mattr=+avx2 -enable-vplan-basic-slp -vplan-verify-each -disable-output < %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; A store group whose column repeats a value computes only the distinct lanes
; and shuffles them out to the width the store expects. A lane that an
; instruction outside the tree still reads is handed over by an extract, and
; that extract reads the narrow value the shuffle widens, not the shuffle: the
; lane numbering is the narrow one, so indexing the wider result would hand the
; outside user the wrong element, and the extract would also have to be placed
; below a definition it does not read.
;
; Four lanes stored from two loaded values, with %v0 repeated three times, and
; %v1 read again by a store of its own.

define void @repeat_lane(ptr noalias %a, ptr noalias %b, ptr noalias %c, i64 %n) {
; CHECK-LABEL: @repeat_lane(
; CHECK:       vector.body:
; CHECK:         %[[LOAD:.+]] = load <2 x i32>
; CHECK:         %[[EXT:.+]] = extractelement <2 x i32> %[[LOAD]], i32 1
; CHECK:         %[[SHUF:.+]] = shufflevector <2 x i32> %[[LOAD]], <2 x i32> poison, <4 x i32> <i32 0, i32 0, i32 1, i32 0>
; CHECK:         store <4 x i32> %[[SHUF]],
; CHECK:         store i32 %[[EXT]], ptr %c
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
  store i32 %v1, ptr %c, align 4
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
