; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - -filetype=obj | spirv-val %}
; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-amd-amdhsa %s -o - | FileCheck %s --check-prefixes=CHECK,UNTYPED
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - -filetype=obj | spirv-val %}
; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-amd-amdhsa --spirv-ext=-SPV_KHR_untyped_pointers %s -o - | FileCheck %s --check-prefixes=CHECK,TYPED
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-amd-amdhsa --spirv-ext=-SPV_KHR_untyped_pointers %s -o - -filetype=obj | spirv-val %}

; Functions in addrspace(4) initialize Generic globals and aggregate members.

; CHECK-DAG: OpName %[[#G:]] "g"
; CHECK-DAG: OpName %[[#S:]] "s"
; CHECK-DAG: %[[#FnTy:]] = OpTypeFunction %[[#]]{{$}}
; CHECK-DAG: %[[#CFnTy:]] = OpTypeFunction %[[#]] %[[#]]
; CHECK-DAG: %[[#GenFnPtrTy:]] = OpTypePointer Generic %[[#FnTy]]
; CHECK-DAG: %[[#CodeFnPtrTy:]] = OpTypePointer CodeSectionINTEL %[[#FnTy]]
; CHECK-DAG: %[[#StructTy:]] = OpTypeStruct %[[#GenFnPtrTy]] %[[#GenFnPtrTy]]
; CHECK-DAG: %[[#ArrTy:]] = OpTypeArray %[[#GenFnPtrTy]] %[[#]]
; CHECK-DAG: %[[#GenCFnPtrTy:]] = OpTypePointer Generic %[[#CFnTy]]
; CHECK-DAG: %[[#CArrTy:]] = OpTypeArray %[[#GenCFnPtrTy]] %[[#]]
; CHECK-DAG: %[[#APfn:]] = OpConstantFunctionPointerINTEL %[[#CodeFnPtrTy]] %[[#]]
; CHECK-DAG: %[[#BPfn:]] = OpConstantFunctionPointerINTEL %[[#CodeFnPtrTy]] %[[#]]
; CHECK-DAG: %[[#ACast:]] = OpSpecConstantOp %[[#GenFnPtrTy]] PtrCastToGeneric %[[#APfn]]
; CHECK-DAG: %[[#BCast:]] = OpSpecConstantOp %[[#GenFnPtrTy]] PtrCastToGeneric %[[#BPfn]]
; CHECK-DAG: %[[#SInit:]] = OpSpecConstantComposite %[[#StructTy]] %[[#ACast]] %[[#BCast]]
; CHECK-DAG: %[[#]] = OpSpecConstantComposite %[[#ArrTy]] %[[#BCast]] %[[#ACast]]
; CHECK-DAG: %[[#CPfn:]] = OpConstantFunctionPointerINTEL %[[#]] %[[#]]
; CHECK-DAG: %[[#CCast:]] = OpSpecConstantOp %[[#GenCFnPtrTy]] PtrCastToGeneric %[[#CPfn]]
; CHECK-DAG: %[[#ACCast:]] = OpSpecConstantOp %[[#GenCFnPtrTy]] Bitcast %[[#ACast]]
; CHECK-DAG: %[[#]] = OpSpecConstantComposite %[[#CArrTy]] %[[#CCast]] %[[#ACCast]]

; UNTYPED-DAG: %[[#G]] = OpUntypedVariableKHR %[[#]] CrossWorkgroup %[[#GenFnPtrTy]] %[[#ACast]]
; UNTYPED-DAG: %[[#S]] = OpUntypedVariableKHR %[[#]] CrossWorkgroup %[[#StructTy]] %[[#SInit]]
; TYPED-DAG: %[[#G]] = OpVariable %[[#]] CrossWorkgroup %[[#ACast]]

%struct.F = type { ptr addrspace(4), ptr addrspace(4) }

@g = addrspace(1) global ptr addrspace(4) @a
@s = addrspace(1) global %struct.F { ptr addrspace(4) @a, ptr addrspace(4) @b }
@arr = addrspace(1) global [2 x ptr addrspace(4)] [ptr addrspace(4) @b, ptr addrspace(4) @a]
@arr2 = addrspace(1) global [2 x ptr addrspace(4)] [ptr addrspace(4) @c, ptr addrspace(4) @a]

define spir_func void @a() addrspace(4) {
  ret void
}

define spir_func void @b() addrspace(4) {
  ret void
}

define spir_func i32 @c(i32 %x) addrspace(4) {
  ret i32 %x
}
