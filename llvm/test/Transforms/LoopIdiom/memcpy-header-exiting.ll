; RUN: opt -passes=loop-idiom -verify-each -S < %s | FileCheck %s

target datalayout = "e-p:64:64:64:64"
target triple = "x86_64-unknown-linux-gnu"

; Adjust both pointers for a negative stride.
define void @memcpy_header_exit_negative_stride(ptr noalias %dst, ptr noalias %src, i32 %n) {
; CHECK-LABEL: @memcpy_header_exit_negative_stride(
; CHECK: entry:
; CHECK-NEXT: [[LAST:%.*]] = add i32 %n, -1
; CHECK-NEXT: [[INDEX:%.*]] = zext i32 [[LAST]] to i64
; CHECK-NEXT: [[OFFSET:%.*]] = mul nsw i64 [[INDEX]], -4
; CHECK-NEXT: [[DST:%.*]] = getelementptr i8, ptr %dst, i64 [[OFFSET]]
; CHECK-NEXT: [[SRC:%.*]] = getelementptr i8, ptr %src, i64 [[OFFSET]]
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 %n to i64
; CHECK-NEXT: [[BYTES:%.*]] = shl nuw nsw i64 [[WIDE]], 2
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 4 [[DST]], ptr align 4 [[SRC]], i64 [[BYTES]], i1 false)
; CHECK-NEXT: br label %header
; CHECK-NOT: store
; CHECK: ret void
;
entry:
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %done = icmp eq i32 %i, %n
  br i1 %done, label %exit, label %body

body:
  %wide = zext i32 %i to i64
  %index = sub nsw i64 0, %wide
  %d = getelementptr i32, ptr %dst, i64 %index
  %s = getelementptr i32, ptr %src, i64 %index
  %value = load i32, ptr %s, align 4
  store i32 %value, ptr %d, align 4
  %next = add nuw i32 %i, 1
  br label %header

exit:
  ret void
}

; Promote a memcpy that may execute zero times.
define void @promote_loop_memcpy_header_exit(ptr noalias %dst, ptr noalias %src, i32 %n) {
; CHECK-LABEL: @promote_loop_memcpy_header_exit(
; CHECK: entry:
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 %n to i64
; CHECK-NEXT: [[BYTES:%.*]] = shl nuw nsw i64 [[WIDE]], 2
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 4 %dst, ptr align 4 %src, i64 [[BYTES]], i1 false)
; CHECK-NEXT: br label %header
; CHECK-NOT: call void @llvm.memcpy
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
  call void @llvm.memcpy.p0.p0.i64(ptr align 4 %d, ptr align 4 %s, i64 4, i1 false)
  %next = add nuw i32 %i, 1
  br label %header

exit:
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
