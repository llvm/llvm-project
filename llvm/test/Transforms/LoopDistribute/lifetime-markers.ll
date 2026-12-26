; RUN: opt -passes=loop-distribute -enable-loop-distribute -verify-loop-info -verify-dom-info -S < %s | FileCheck %s

; Ensure LoopDistribute removes all lifetime markers in the function for any
; alloca that has a lifetime marker inside a distributed loop. Otherwise,
; removeUnusedInsts() drops the markers from the distributed loops while leaving
; markers in the versioned fallback loop or elsewhere in the function intact,
; causing accesses to dead stack objects (and allowing StackColoring to merge
; simultaneously live slots).

define i32 @repro_with_memchecks(ptr %c, ptr %d, i64 %n) {
; CHECK-LABEL: define i32 @repro_with_memchecks(
; CHECK:       loop.lver.check:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       loop.lver.orig:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       loop.ldist1:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       loop.ldist2:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       loop:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       {{^}}exit:
entry:
  %t = alloca [8 x i32], align 16
  %u = alloca [8 x i32], align 16
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi i32 [ 0, %entry ], [ %sum.next, %loop ]
  %i.next = add nuw nsw i64 %i, 1
  call void @llvm.lifetime.start.p0(ptr %t)
  %ti = getelementptr inbounds i32, ptr %t, i64 %i
  store i32 1, ptr %ti, align 4
  %ci = getelementptr inbounds i32, ptr %c, i64 %i
  %x = load i32, ptr %ci, align 4
  %cj = getelementptr inbounds i32, ptr %c, i64 %i.next
  store i32 %x, ptr %cj, align 4
  %y = load i32, ptr %ti, align 4
  call void @llvm.lifetime.end.p0(ptr %t)
  call void @llvm.lifetime.start.p0(ptr %u)
  %uj = getelementptr inbounds i32, ptr %u, i64 %i.next
  store i32 7, ptr %uj, align 4
  call void @llvm.lifetime.end.p0(ptr %u)
  %di = getelementptr inbounds i32, ptr %d, i64 %i
  store i32 0, ptr %di, align 4
  %sum.next = add i32 %sum, %y
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %sum.next
}

define i32 @no_memchecks_with_outside_markers(ptr noalias %c, ptr noalias %d, i64 %n) {
; CHECK-LABEL: define i32 @no_memchecks_with_outside_markers(
; CHECK:       entry:
; CHECK-NEXT:    %t = alloca [8 x i32], align 16
; CHECK-NEXT:    %u = alloca [8 x i32], align 16
; CHECK-NEXT:    %unrelated = alloca i32, align 4
; CHECK-NEXT:    call void @llvm.lifetime.start.p0(ptr %unrelated)
; CHECK-NEXT:    store i32 42, ptr %unrelated, align 4
; CHECK-NEXT:    call void @llvm.lifetime.end.p0(ptr %unrelated)
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       loop.ldist1:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       loop.ldist2:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       loop:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       exit:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       ret i32
entry:
  %t = alloca [8 x i32], align 16
  %u = alloca [8 x i32], align 16
  %unrelated = alloca i32, align 4
  call void @llvm.lifetime.start.p0(ptr %unrelated)
  store i32 42, ptr %unrelated, align 4
  call void @llvm.lifetime.end.p0(ptr %unrelated)
  call void @llvm.lifetime.start.p0(ptr %u)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi i32 [ 0, %entry ], [ %sum.next, %loop ]
  %i.next = add nuw nsw i64 %i, 1
  call void @llvm.lifetime.start.p0(ptr %t)
  %ti = getelementptr inbounds i32, ptr %t, i64 %i
  store i32 1, ptr %ti, align 4
  %ci = getelementptr inbounds i32, ptr %c, i64 %i
  %x = load i32, ptr %ci, align 4
  %cj = getelementptr inbounds i32, ptr %c, i64 %i.next
  store i32 %x, ptr %cj, align 4
  %y = load i32, ptr %ti, align 4
  call void @llvm.lifetime.end.p0(ptr %t)
  %uj = getelementptr inbounds i32, ptr %u, i64 %i.next
  store i32 7, ptr %uj, align 4
  call void @llvm.lifetime.end.p0(ptr %u)
  %di = getelementptr inbounds i32, ptr %d, i64 %i
  store i32 0, ptr %di, align 4
  %sum.next = add i32 %sum, %y
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  call void @llvm.lifetime.start.p0(ptr %t)
  store i32 0, ptr %t, align 4
  call void @llvm.lifetime.end.p0(ptr %t)
  ret i32 %sum.next
}

define void @not_distributed_preserves_markers(ptr noalias %a, ptr noalias %b, i64 %n) {
; CHECK-LABEL: define void @not_distributed_preserves_markers(
; CHECK-NOT:   .ldist
; CHECK:       call void @llvm.lifetime.start.p0(ptr %t)
; CHECK:       call void @llvm.lifetime.end.p0(ptr %t)
; CHECK:       ret void
entry:
  %t = alloca [8 x i32], align 16
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i.next = add nuw nsw i64 %i, 1
  call void @llvm.lifetime.start.p0(ptr %t)
  %ti = getelementptr inbounds i32, ptr %t, i64 %i
  store i32 1, ptr %ti, align 4
  %ai = getelementptr inbounds i32, ptr %a, i64 %i
  %bi = getelementptr inbounds i32, ptr %b, i64 %i
  %x = load i32, ptr %bi, align 4
  store i32 %x, ptr %ai, align 4
  call void @llvm.lifetime.end.p0(ptr %t)
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define i32 @lifetime_unused_and_poison(ptr %c, ptr %d, i64 %n) {
; CHECK-LABEL: define i32 @lifetime_unused_and_poison(
; CHECK:       loop.lver.orig:
; CHECK-NOT:   @llvm.lifetime.start.p0(ptr %t)
; CHECK-NOT:   @llvm.lifetime.end.p0(ptr %t)
; CHECK-NOT:   @llvm.lifetime.start.p0(ptr %v)
; CHECK:       {{^}}loop.ldist1:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       {{^}}loop.ldist2:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       {{^}}loop:
; CHECK-NOT:   @llvm.lifetime.
; CHECK:       {{^}}exit:
; CHECK-NEXT:    %sum.next.lcssa = phi i32
; CHECK-NEXT:    store i32 42, ptr %v, align 4
; CHECK-NEXT:    ret i32 %sum.next.lcssa
entry:
  %t = alloca [8 x i32], align 16
  %v = alloca i32, align 4
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi i32 [ 0, %entry ], [ %sum.next, %loop ]
  %i.next = add nuw nsw i64 %i, 1
  call void @llvm.lifetime.start.p0(ptr poison)
  call void @llvm.lifetime.start.p0(ptr %v)
  call void @llvm.lifetime.start.p0(ptr %t)
  %ti = getelementptr inbounds i32, ptr %t, i64 %i
  store i32 1, ptr %ti, align 4
  %ci = getelementptr inbounds i32, ptr %c, i64 %i
  %x = load i32, ptr %ci, align 4
  %cj = getelementptr inbounds i32, ptr %c, i64 %i.next
  store i32 %x, ptr %cj, align 4
  %y = load i32, ptr %ti, align 4
  call void @llvm.lifetime.end.p0(ptr %t)
  %di = getelementptr inbounds i32, ptr %d, i64 %i
  store i32 0, ptr %di, align 4
  %sum.next = add i32 %sum, %y
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  store i32 42, ptr %v, align 4
  ret i32 %sum.next
}

declare void @llvm.lifetime.start.p0(ptr)
declare void @llvm.lifetime.end.p0(ptr)
