; REQUIRES: x86-registered-target
; RUN: opt < %s -passes=rel-lookup-table-converter -relocation-model=pic -S | FileCheck %s

target datalayout = "e-p:64:64"
target triple = "x86_64-unknown-linux-gnu"

@first = internal constant i8 0
@last = internal constant i8 64
; CHECK: @table = internal constant [65 x ptr]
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

; The narrow offset would wrap for index 64 before the fix.
define ptr @lookup(i8 %index) {
; CHECK-LABEL: define ptr @lookup(
; CHECK-NEXT:    %gep = getelementptr inbounds ptr, ptr @table, i8 %index
; CHECK-NEXT:    %p = load ptr, ptr %gep, align 8
; CHECK-NEXT:    ret ptr %p
  %gep = getelementptr inbounds ptr, ptr @table, i8 %index
  %p = load ptr, ptr %gep, align 8
  ret ptr %p
}

@table_i32 = internal constant [2 x ptr] [ptr @first, ptr @last]
define ptr @lookup_i32(i32 %index) {
; CHECK-LABEL: define ptr @lookup_i32(
; CHECK-NEXT:    %gep = getelementptr inbounds ptr, ptr @table_i32, i32 %index
; CHECK-NEXT:    %p = load ptr, ptr %gep, align 8
; CHECK-NEXT:    ret ptr %p
  %gep = getelementptr inbounds ptr, ptr @table_i32, i32 %index
  %p = load ptr, ptr %gep, align 8
  ret ptr %p
}

@table_i128 = internal constant [2 x ptr] [ptr @first, ptr @last]
define ptr @lookup_i128(i128 %index) {
; CHECK-LABEL: define ptr @lookup_i128(
; CHECK-NEXT:    %gep = getelementptr inbounds ptr, ptr @table_i128, i128 %index
; CHECK-NEXT:    %p = load ptr, ptr %gep, align 8
; CHECK-NEXT:    ret ptr %p
  %gep = getelementptr inbounds ptr, ptr @table_i128, i128 %index
  %p = load ptr, ptr %gep, align 8
  ret ptr %p
}

define i32 @main() {
  %p = call ptr @lookup(i8 64)
  %ok = icmp eq ptr %p, @last
  %r = select i1 %ok, i32 0, i32 1
  ret i32 %r
}
