; RUN: llc -O0 -mtriple=spirv64-unknown-unknown < %s | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown -filetype=obj < %s  | spirv-val %}

@glob = addrspace(1) global i32 0
@glob_alias = alias i32, ptr addrspace(1) @glob

define spir_kernel void @kernel() addrspace(4) {
; CHECK: OpName %[[#KERNEL:]] "kernel"
; CHECK-NEXT: OpName %[[#GLOB:]] "glob"
; CHECK-NEXT: OpName %[[#ENTRY:]] "entry"
; CHECK-NEXT: OpDecorate %[[#GLOB]] LinkageAttributes "glob" Export
; CHECK-NEXT: %[[#VOID:]] = OpTypeVoid
; CHECK-NEXT: %[[#FN_TY:]] = OpTypeFunction %[[#VOID]]
; CHECK-NEXT: %[[#I32:]] = OpTypeInt 32 0
; CHECK-NEXT: %[[#PTR:]] = OpTypePointer CrossWorkgroup %[[#I32]]
; CHECK-NEXT: %[[#NULL:]] = OpConstantNull %[[#I32]]
; CHECK-NEXT: %[[#GLOB]] = OpVariable %[[#PTR]] CrossWorkgroup %[[#NULL]]
; CHECK-NEXT: %[[#KERNEL]] = OpFunction %[[#VOID]] None %[[#FN_TY]]              ; -- Begin function kernel
; CHECK-NEXT: %[[#ENTRY]] = OpLabel
; CHECK-NEXT: OpStore %[[#GLOB]] %[[#NULL]] Aligned 4
entry:
  store i32 0, ptr addrspace(1) @glob_alias
  ret void
}
