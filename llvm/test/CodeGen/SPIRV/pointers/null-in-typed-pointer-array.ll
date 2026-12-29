; All nulls of an address space are one constant. In a constant array or vector
; of typed pointers, a null element is a null of the element type, and other
; uses of null keep their own type.

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_masked_gather_scatter %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_masked_gather_scatter %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#F32:]] = OpTypeFloat 32
; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I32PTR:]] = OpTypePointer CrossWorkgroup %[[#I32]]
; CHECK-DAG: %[[#F32PTR:]] = OpTypePointer CrossWorkgroup %[[#F32]]
; CHECK-DAG: %[[#I8PTR:]] = OpTypePointer CrossWorkgroup %[[#I8]]
; CHECK-DAG: %[[#ARR:]] = OpTypeArray %[[#I32PTR]] %[[#]]
; CHECK-DAG: %[[#FARR:]] = OpTypeArray %[[#F32PTR]] %[[#]]
; CHECK-DAG: %[[#VEC:]] = OpTypeVector %[[#I32PTR]] 2
; CHECK-DAG: %[[#NULL:]] = OpConstantNull %[[#I32PTR]]
; CHECK-DAG: %[[#FNULL:]] = OpConstantNull %[[#F32PTR]]
; CHECK-DAG: %[[#I8NULL:]] = OpConstantNull %[[#I8PTR]]
; CHECK-DAG: OpSpecConstantComposite %[[#ARR]] %[[#]] %[[#NULL]]
; CHECK-DAG: OpSpecConstantComposite %[[#FARR]] %[[#]] %[[#FNULL]]
; CHECK-DAG: OpSpecConstantComposite %[[#VEC]] %[[#]] %[[#NULL]]
; CHECK-DAG: OpVariable %[[#]] CrossWorkgroup %[[#I8NULL]]

@g = addrspace(1) global i32 0
@f = addrspace(1) global float 0.0
@arr = addrspace(1) global [2 x ptr addrspace(1)] [ptr addrspace(1) @g, ptr addrspace(1) null]
@farr = addrspace(1) global [2 x ptr addrspace(1)] [ptr addrspace(1) @f, ptr addrspace(1) null]
@vec = addrspace(1) global <2 x ptr addrspace(1)> <ptr addrspace(1) @g, ptr addrspace(1) null>
@n = addrspace(1) global ptr addrspace(1) null

; CHECK: OpFunction
; CHECK: %[[#E:]] = OpCompositeExtract %[[#I32PTR]] %[[#]] 1
; CHECK: OpLoad %[[#I32]] %[[#E]]
define spir_kernel void @extract(ptr addrspace(1) %out) {
  %p = extractvalue [2 x ptr addrspace(1)] [ptr addrspace(1) @g, ptr addrspace(1) null], 1
  %v = load i32, ptr addrspace(1) %p
  store i32 %v, ptr addrspace(1) %out
  ret void
}
