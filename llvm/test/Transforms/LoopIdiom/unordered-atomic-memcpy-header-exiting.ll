; RUN: opt -passes=loop-idiom -verify-each -S < %s | FileCheck %s

target datalayout = "e-p:64:64:64:64"
target triple = "x86_64-unknown-linux-gnu"

; Do not promote atomic copies that may execute zero times.
define void @atomic_header_exit_maybe_zero(ptr noalias %dst, ptr noalias %src, i32 %n) {
; CHECK-LABEL: @atomic_header_exit_maybe_zero(
; CHECK-NOT: @llvm.memcpy.element.unordered.atomic
; CHECK: [[VALUE:%.*]] = load atomic i32, ptr %s unordered, align 4
; CHECK-NEXT: store atomic i32 [[VALUE]], ptr %d unordered, align 4
; CHECK-NOT: @llvm.memcpy.element.unordered.atomic
; CHECK: ret void
;
entry:
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %done = icmp eq i32 %i, %n
  br i1 %done, label %exit, label %body

body:
  %index = zext i32 %i to i64
  %d = getelementptr i32, ptr %dst, i64 %index
  %s = getelementptr i32, ptr %src, i64 %index
  %value = load atomic i32, ptr %s unordered, align 4
  store atomic i32 %value, ptr %d unordered, align 4
  %next = add nuw i32 %i, 1
  br label %header

exit:
  ret void
}

; Promote atomic copies with a known nonzero execution count.
define void @atomic_header_exit_nonzero(ptr noalias %dst, ptr noalias %src, i32 %n) {
; CHECK-LABEL: @atomic_header_exit_nonzero(
; CHECK: entry:
; CHECK-NEXT: [[COUNT:%.*]] = or i32 %n, 1
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 [[COUNT]] to i64
; CHECK-NEXT: [[BYTES:%.*]] = shl nuw nsw i64 [[WIDE]], 2
; CHECK-NEXT: call void @llvm.memcpy.element.unordered.atomic.p0.p0.i64(ptr align 4 %dst, ptr align 4 %src, i64 [[BYTES]], i32 4)
; CHECK-NEXT: br label %header
; CHECK-NOT: store atomic
; CHECK: ret void
;
entry:
  %count = or i32 %n, 1
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %done = icmp eq i32 %i, %count
  br i1 %done, label %exit, label %body

body:
  %index = zext i32 %i to i64
  %d = getelementptr i32, ptr %dst, i64 %index
  %s = getelementptr i32, ptr %src, i64 %index
  %value = load atomic i32, ptr %s unordered, align 4
  store atomic i32 %value, ptr %d unordered, align 4
  %next = add nuw i32 %i, 1
  br label %header

exit:
  ret void
}

; The atomic copy executes at least once whenever the loop is entered.
define void @atomic_guarded_count(ptr noalias %dst, ptr noalias %src, i32 %n) {
; CHECK-LABEL: @atomic_guarded_count(
; CHECK: preheader:
; CHECK-NEXT: [[COUNT:%.*]] = add i32 %n, 1
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 [[COUNT]] to i64
; CHECK-NEXT: [[BYTES:%.*]] = shl nuw nsw i64 [[WIDE]], 2
; CHECK-NEXT: call void @llvm.memcpy.element.unordered.atomic.p0.p0.i64(ptr align 4 %dst, ptr align 4 %src, i64 [[BYTES]], i32 4)
; CHECK-NEXT: br label %loop
; CHECK-NOT: store atomic
; CHECK: ret void
;
entry:
  %guard = icmp sge i32 %n, 0
  br i1 %guard, label %preheader, label %exit

preheader:
  br label %loop

loop:
  %i = phi i32 [ %n, %preheader ], [ %next, %loop ]
  %idx = zext i32 %i to i64
  %sp = getelementptr inbounds i32, ptr %src, i64 %idx
  %dp = getelementptr inbounds i32, ptr %dst, i64 %idx
  %v = load atomic i32, ptr %sp unordered, align 4
  store atomic i32 %v, ptr %dp unordered, align 4
  %next = add nsw i32 %i, -1
  %done = icmp eq i32 %i, 0
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
