; A GEP over ptr elements keeps its stride when used with an i32 pointer.

; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#CHAR:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#INT:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#LONG:]] = OpTypeInt 64 0
; CHECK-DAG: %[[#PTR_CHAR:]] = OpTypePointer CrossWorkgroup %[[#CHAR]]
; CHECK-DAG: %[[#PTR_PTR:]] = OpTypePointer CrossWorkgroup %[[#PTR_CHAR]]
; CHECK-DAG: %[[#PTR_INT:]] = OpTypePointer CrossWorkgroup %[[#INT]]
; CHECK-DAG: %[[#STRUCT:]] = OpTypeStruct %[[#PTR_CHAR]] %[[#INT]]
; CHECK-DAG: %[[#PTR_STRUCT:]] = OpTypePointer CrossWorkgroup %[[#STRUCT]]
; CHECK-DAG: %[[#TWO:]] = OpConstant %[[#LONG]] 2
; CHECK-DAG: %[[#ZERO:]] = OpConstantNull %[[#INT]]

%struct.S = type { ptr addrspace(1), i32 }

; CHECK-LABEL: Begin function icmp
; CHECK: %[[#P:]] = OpFunctionParameter %[[#PTR_PTR]]
; CHECK: %[[#A:]] = OpInBoundsPtrAccessChain %[[#PTR_INT]]
; CHECK: %[[#B:]] = OpInBoundsPtrAccessChain %[[#PTR_PTR]] %[[#P]] %[[#TWO]]
; CHECK: %[[#CAST:]] = OpBitcast %[[#PTR_INT]] %[[#B]]
; CHECK: OpPtrEqual %[[#]] %[[#A]] %[[#CAST]]
define spir_func i1 @icmp(ptr addrspace(1) %p, ptr addrspace(1) %q, i64 %i) {
  %a = getelementptr inbounds i32, ptr addrspace(1) %q, i64 %i
  %b = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %p, i64 2
  %r = icmp eq ptr addrspace(1) %a, %b
  ret i1 %r
}

; CHECK-LABEL: Begin function icmp_member
; CHECK: %[[#P:]] = OpFunctionParameter %[[#PTR_STRUCT]]
; CHECK: %[[#A:]] = OpInBoundsPtrAccessChain %[[#PTR_INT]]
; CHECK: %[[#B:]] = OpInBoundsPtrAccessChain %[[#PTR_PTR]] %[[#P]] %[[#TWO]] %[[#ZERO]]
; CHECK: %[[#CAST:]] = OpBitcast %[[#PTR_INT]] %[[#B]]
; CHECK: OpPtrEqual %[[#]] %[[#A]] %[[#CAST]]
define spir_func i1 @icmp_member(ptr addrspace(1) %p, ptr addrspace(1) %q, i64 %i) {
  %a = getelementptr inbounds i32, ptr addrspace(1) %q, i64 %i
  %b = getelementptr inbounds %struct.S, ptr addrspace(1) %p, i64 2, i32 0
  %r = icmp eq ptr addrspace(1) %a, %b
  ret i1 %r
}

; CHECK-LABEL: Begin function select
; CHECK: %[[#P:]] = OpFunctionParameter %[[#PTR_PTR]]
; CHECK: %[[#A:]] = OpInBoundsPtrAccessChain %[[#PTR_INT]]
; CHECK: %[[#B:]] = OpInBoundsPtrAccessChain %[[#PTR_PTR]] %[[#P]] %[[#TWO]]
; CHECK: %[[#CAST:]] = OpBitcast %[[#PTR_INT]] %[[#B]]
; CHECK: OpSelect %[[#PTR_INT]] %[[#]] %[[#A]] %[[#CAST]]
define spir_func ptr addrspace(1) @select(ptr addrspace(1) %p, ptr addrspace(1) %q, i64 %i, i1 %c) {
  %a = getelementptr inbounds i32, ptr addrspace(1) %q, i64 %i
  %b = getelementptr inbounds ptr addrspace(1), ptr addrspace(1) %p, i64 2
  %r = select i1 %c, ptr addrspace(1) %a, ptr addrspace(1) %b
  ret ptr addrspace(1) %r
}
