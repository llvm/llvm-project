; REQUIRES: x86-registered-target
; RUN: opt < %s -passes=rel-lookup-table-converter -relocation-model=pic -S | FileCheck %s

; Pointer size and index size may differ.
target datalayout = "e-p:64:64:64:32"
target triple = "x86_64-unknown-linux-gnu"

@first = internal constant i8 0
@last = internal constant i8 1
@table = internal constant [2 x ptr] [ptr @first, ptr @last]

define ptr @lookup(i32 %index) {
; CHECK-LABEL: define ptr @lookup(
; CHECK-NEXT:    %reltable.shift = shl i32 %index, 2
; CHECK-NEXT:    %reltable.intrinsic = call ptr @llvm.load.relative.i32(ptr @table.rel, i32 %reltable.shift)
; CHECK-NEXT:    ret ptr %reltable.intrinsic
  %gep = getelementptr inbounds ptr, ptr @table, i32 %index
  %p = load ptr, ptr %gep, align 8
  ret ptr %p
}

@wide = internal constant [2 x ptr] [ptr @first, ptr @last]
define ptr @lookup_wide(i64 %index) {
; CHECK-LABEL: define ptr @lookup_wide(
; CHECK-NEXT:    %gep = getelementptr inbounds ptr, ptr @wide, i64 %index
; CHECK-NEXT:    %p = load ptr, ptr %gep, align 8
; CHECK-NEXT:    ret ptr %p
  %gep = getelementptr inbounds ptr, ptr @wide, i64 %index
  %p = load ptr, ptr %gep, align 8
  ret ptr %p
}
