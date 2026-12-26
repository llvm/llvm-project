; A select or freeze of an aggregate is lowered to a single value-id just like a
; PHI, so a multi-register `with.overflow` arm must likewise be reassembled into
; a composite. See https://github.com/llvm/llvm-project/issues/203586.
; The same holds for a store, an insertvalue and a call argument.

; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64 %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64 %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#I64:]] = OpTypeInt 64 0
; CHECK-DAG: %[[#BOOL:]] = OpTypeBool
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#STRUCT:]] = OpTypeStruct %[[#I64]] %[[#BOOL]]
; CHECK-DAG: %[[#WIDE:]] = OpTypeStruct %[[#STRUCT]] %[[#I32]]

; CHECK: OpSelect %[[#STRUCT]]
define i64 @select_overflow(i64 %a, i64 %b, i1 %c) {
  %add = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %a, i64 %b)
  %sub = call { i64, i1 } @llvm.usub.with.overflow.i64(i64 %a, i64 %b)
  %sel = select i1 %c, { i64, i1 } %add, { i64, i1 } %sub
  %v = extractvalue { i64, i1 } %sel, 0
  %o = extractvalue { i64, i1 } %sel, 1
  %z = zext i1 %o to i64
  %r = add i64 %v, %z
  ret i64 %r
}

define i64 @freeze_overflow(i64 %a, i64 %b) {
  %mul = call { i64, i1 } @llvm.umul.with.overflow.i64(i64 %a, i64 %b)
  %frz = freeze { i64, i1 } %mul
  %v = extractvalue { i64, i1 } %frz, 0
  %o = extractvalue { i64, i1 } %frz, 1
  %z = zext i1 %o to i64
  %r = add i64 %v, %z
  ret i64 %r
}

; CHECK-LABEL: Begin function store_overflow
; CHECK: %[[#ST:]] = OpCompositeInsert %[[#STRUCT]] %[[#]] %[[#]] 1
; CHECK: OpStore %[[#]] %[[#ST]]
define void @store_overflow(i64 %a, i64 %b, ptr %p) {
  %add = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %a, i64 %b)
  store { i64, i1 } %add, ptr %p
  ret void
}

; CHECK-LABEL: Begin function insertvalue_wider_overflow
; CHECK: %[[#IW:]] = OpCompositeInsert %[[#STRUCT]] %[[#]] %[[#]] 1
; CHECK: OpCompositeInsert %[[#WIDE]] %[[#IW]] %[[#]] 0
define i64 @insertvalue_wider_overflow(i64 %a, i64 %b) {
  %add = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %a, i64 %b)
  %w = insertvalue { { i64, i1 }, i32 } poison, { i64, i1 } %add, 0
  %v = extractvalue { { i64, i1 }, i32 } %w, 0, 0
  ret i64 %v
}

; CHECK-LABEL: Begin function insertvalue_into_overflow
; CHECK: %[[#II:]] = OpCompositeInsert %[[#STRUCT]] %[[#]] %[[#]] 1
; CHECK: OpCompositeInsert %[[#STRUCT]] %[[#]] %[[#II]] 0
define i1 @insertvalue_into_overflow(i64 %a, i64 %b) {
  %add = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %a, i64 %b)
  %w = insertvalue { i64, i1 } %add, i64 0, 0
  %o = extractvalue { i64, i1 } %w, 1
  ret i1 %o
}

; CHECK-LABEL: Begin function call_arg_overflow
; CHECK: %[[#CA:]] = OpCompositeInsert %[[#STRUCT]] %[[#]] %[[#]] 1
; CHECK: OpFunctionCall %[[#]] %[[#]] %[[#CA]]
define void @call_arg_overflow(i64 %a, i64 %b) {
  %add = call { i64, i1 } @llvm.uadd.with.overflow.i64(i64 %a, i64 %b)
  call void @consume({ i64, i1 } %add)
  ret void
}

declare void @consume({ i64, i1 })
declare { i64, i1 } @llvm.uadd.with.overflow.i64(i64, i64)
declare { i64, i1 } @llvm.usub.with.overflow.i64(i64, i64)
declare { i64, i1 } @llvm.umul.with.overflow.i64(i64, i64)
