; REQUIRES: x86-registered-target
; RUN: opt < %s -passes=rel-lookup-table-converter -relocation-model=pic -S | FileCheck %s

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

@first = internal constant i8 0
@last = internal constant i8 64
@table = internal constant [65 x ptr] [
  ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first,
  ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first,
  ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first,
  ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first,
  ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first,
  ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first,
  ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first,
  ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first, ptr @first,
  ptr @last
]

define ptr @lookup(i8 %index) {
; CHECK-LABEL: define ptr @lookup(
; CHECK-NEXT:    [[INDEX:%.*]] = sext i8 %index to i64
; CHECK-NEXT:    [[OFFSET:%.*]] = shl i64 [[INDEX]], 2
; CHECK-NEXT:    [[POINTER:%.*]] = call ptr @llvm.load.relative.i64(ptr @table.rel, i64 [[OFFSET]])
; CHECK-NEXT:    ret ptr [[POINTER]]
  %gep = getelementptr inbounds ptr, ptr @table, i8 %index
  %p = load ptr, ptr %gep, align 8
  ret ptr %p
}
