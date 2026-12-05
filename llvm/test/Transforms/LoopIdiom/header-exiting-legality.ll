; RUN: opt -passes=loop-idiom -verify-each -S < %s | FileCheck %s

target datalayout = "e-p:64:64:64:64"
target triple = "x86_64-unknown-linux-gnu"

; The store does not dominate the latch.
define void @bypass_store(ptr %dst, i32 %n, i1 %skip) {
; CHECK-LABEL: @bypass_store(
; CHECK-NOT: call void @llvm.memset
; CHECK: store i32 0, ptr %d, align 4
; CHECK-NOT: call void @llvm.memset
; CHECK: ret void
;
entry:
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %done = icmp eq i32 %i, %n
  br i1 %done, label %exit, label %body

body:
  br i1 %skip, label %latch, label %write

write:
  %index = zext i32 %i to i64
  %d = getelementptr i32, ptr %dst, i64 %index
  store i32 0, ptr %d, align 4
  br label %latch

latch:
  %next = add nuw i32 %i, 1
  br label %header

exit:
  ret void
}

; The header is not the only exiting block.
define void @non_header_exit(ptr %dst, i32 %n) {
; CHECK-LABEL: @non_header_exit(
; CHECK-NOT: call void @llvm.memset
; CHECK: store i32 0, ptr %d, align 4
; CHECK-NOT: call void @llvm.memset
; CHECK: ret void
;
entry:
  br label %header

header:
  %i = phi i32 [ 0, %entry ], [ %next, %write ]
  %done = icmp eq i32 %i, %n
  br i1 %done, label %exit, label %body

body:
  %early = icmp eq i32 %i, 8
  br i1 %early, label %exit, label %write

write:
  %index = zext i32 %i to i64
  %d = getelementptr i32, ptr %dst, i64 %index
  store i32 0, ptr %d, align 4
  %next = add nuw i32 %i, 1
  br label %header

exit:
  ret void
}
