; RUN: opt -passes='loop(loop-reduce),verify' -S < %s | FileCheck %s

; An indirectbr keeps LoopSimplify from merging the backedges.

target datalayout = "n8:16:32:64"

define void @test(i32 %selector, ptr %target) {
; CHECK-LABEL: define void @test(
; CHECK:       loop:
; CHECK-NEXT:    [[IV:%.*]] = phi i32 [ [[LATCH_NEXT:%.*]], %latch ], [ [[LOOP_NEXT:%.*]], %loop ], [ [[LOOP_NEXT]], %loop ], [ 0, %entry ]
; CHECK:         [[LOOP_NEXT]] = add i32 [[IV]], -1
; CHECK-NOT:     add i32 [[IV]], -1
; CHECK:         switch i32 %selector
entry:
  br label %loop

loop:
  %iv = phi i32 [ %next, %latch ], [ 0, %entry ], [ %next, %loop ], [ %next, %loop ]
  %next = add i32 %iv, 1
  switch i32 %selector, label %latch [
    i32 0, label %loop
    i32 1, label %loop
  ]

latch:
  indirectbr ptr %target, [label %loop, label %inner.entry]

inner.entry:
  br label %inner

inner:
  %j = phi i32 [ 0, %inner.entry ], [ %j.next, %inner ]
  %j.next = add i32 %j, 1
  %sum = add i32 %j, %iv
  %cmp = icmp eq i32 %sum, 0
  br label %inner
}
