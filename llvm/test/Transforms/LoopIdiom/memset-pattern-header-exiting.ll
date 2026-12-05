; RUN: opt -passes=loop-idiom -verify-each -S < %s | FileCheck %s

target datalayout = "e-p:64:64:64:64"
target triple = "x86_64-apple-darwin10.0.0"

; Use the backedge taken count as the pattern count.
define void @memset_pattern_header_exit(ptr %dst, i32 %n) {
; CHECK-LABEL: @memset_pattern_header_exit(
; CHECK: entry:
; CHECK-NEXT: [[COUNT:%.*]] = zext i32 %n to i64
; CHECK-NEXT: call void @llvm.experimental.memset.pattern.p0.i32.i64(ptr align 4 %dst, i32 16909060, i64 [[COUNT]], i1 false)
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
  %index = zext i32 %i to i64
  %d = getelementptr i32, ptr %dst, i64 %index
  store i32 16909060, ptr %d, align 4
  %next = add nuw i32 %i, 1
  br label %header

exit:
  ret void
}
