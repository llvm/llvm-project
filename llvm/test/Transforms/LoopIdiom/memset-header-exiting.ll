; RUN: opt -passes=loop-idiom -verify-each -S < %s | FileCheck %s

target datalayout = "e-p:64:64:64:64"
target triple = "x86_64-unknown-linux-gnu"

; GH50308: The loop may exit before the first store.
define void @memset_header_exit(ptr %start, ptr %end) {
; CHECK-LABEL: @memset_header_exit(
; CHECK: entry:
; CHECK-NEXT: [[START:%.*]] = ptrtoaddr ptr %start to i64
; CHECK-NEXT: [[END:%.*]] = ptrtoaddr ptr %end to i64
; CHECK-NEXT: [[BYTES:%.*]] = sub i64 [[END]], [[START]]
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr align 1 %start, i8 1, i64 [[BYTES]], i1 false)
; CHECK-NEXT: br label %header
; CHECK-NOT: store
; CHECK: ret void
;
entry:
  br label %header

header:
  %ptr = phi ptr [ %start, %entry ], [ %next, %body ]
  %done = icmp eq ptr %ptr, %end
  br i1 %done, label %exit, label %body

body:
  %next = getelementptr inbounds i8, ptr %ptr, i64 1
  store i8 1, ptr %ptr, align 1
  br label %header

exit:
  ret void
}

; Negative stride with a narrow execution count.
define void @memset_header_exit_negative_stride(ptr %dst, i32 %n) {
; CHECK-LABEL: @memset_header_exit_negative_stride(
; CHECK: entry:
; CHECK-NEXT: [[LAST:%.*]] = add i32 %n, -1
; CHECK-NEXT: [[INDEX:%.*]] = zext i32 [[LAST]] to i64
; CHECK-NEXT: [[OFFSET:%.*]] = mul nsw i64 [[INDEX]], -4
; CHECK-NEXT: [[DST:%.*]] = getelementptr i8, ptr %dst, i64 [[OFFSET]]
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 %n to i64
; CHECK-NEXT: [[BYTES:%.*]] = shl nuw nsw i64 [[WIDE]], 2
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr align 4 [[DST]], i8 0, i64 [[BYTES]], i1 false)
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
  store i32 0, ptr %d, align 4
  %next = add nuw i32 %i, 1
  br label %header

exit:
  ret void
}

; Promote a memset that may execute zero times.
define void @promote_loop_memset_header_exit(ptr %dst, i32 %n, i8 %value) {
; CHECK-LABEL: @promote_loop_memset_header_exit(
; CHECK: entry:
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 %n to i64
; CHECK-NEXT: [[BYTES:%.*]] = shl nuw nsw i64 [[WIDE]], 2
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr align 4 %dst, i8 %value, i64 [[BYTES]], i1 false)
; CHECK-NEXT: br label %header
; CHECK-NOT: call void @llvm.memset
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
  call void @llvm.memset.p0.i64(ptr align 4 %d, i8 %value, i64 4, i1 false)
  %next = add nuw i32 %i, 1
  br label %header

exit:
  ret void
}

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
