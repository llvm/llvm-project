; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - -filetype=obj | spirv-val %}

; A select of a function pointer and null or poison must use the type of the
; OpFunction, which uses the deduced pointee types of pointer arguments, and use
; a null or undef of that type directly, also if the function is defined later.

; CHECK-DAG: %[[#Void:]] = OpTypeVoid
; CHECK-DAG: %[[#Struct:]] = OpTypeStruct %[[#]]
; CHECK-DAG: %[[#StructPtr:]] = OpTypePointer Function %[[#Struct]]
; CHECK-DAG: %[[#FunTy:]] = OpTypeFunction %[[#Void]] %[[#StructPtr]]
; CHECK-DAG: %[[#FunPtrTy:]] = OpTypePointer CodeSectionINTEL %[[#FunTy]]
; CHECK-DAG: %[[#Null:]] = OpConstantNull %[[#FunPtrTy]]
; CHECK-DAG: %[[#Undef:]] = OpUndef %[[#FunPtrTy]]
; CHECK-DAG: %[[#FP:]] = OpConstantFunctionPointerINTEL %[[#FunPtrTy]] %[[#Callee:]]
; CHECK-DAG: %[[#FPLater:]] = OpConstantFunctionPointerINTEL %[[#FunPtrTy]] %[[#Later:]]

; CHECK: %[[#Callee]] = OpFunction %[[#Void]] None %[[#FunTy]]

; CHECK-LABEL: ; -- Begin function null
; CHECK: %[[#Sel:]] = OpSelect %[[#FunPtrTy]] %[[#]] %[[#FP]] %[[#Null]]
; CHECK: OpFunctionPointerCallINTEL %[[#Void]] %[[#Sel]] %[[#]]

; CHECK-LABEL: ; -- Begin function poison
; CHECK: %[[#Sel:]] = OpSelect %[[#FunPtrTy]] %[[#]] %[[#FP]] %[[#Undef]]
; CHECK: OpFunctionPointerCallINTEL %[[#Void]] %[[#Sel]] %[[#]]

; CHECK-LABEL: ; -- Begin function defined_later
; CHECK: %[[#Sel:]] = OpSelect %[[#FunPtrTy]] %[[#]] %[[#FPLater]] %[[#Null]]
; CHECK: OpFunctionPointerCallINTEL %[[#Void]] %[[#Sel]] %[[#]]

; CHECK: %[[#Later]] = OpFunction %[[#Void]] None %[[#FunTy]]

%struct = type { ptr }

define spir_func void @callee(ptr byval(%struct) %p) {
  ret void
}

define spir_kernel void @null(i1 %c) {
  %a = alloca %struct
  %fp = select i1 %c, ptr @callee, ptr null
  call spir_func void %fp(ptr byval(%struct) %a)
  ret void
}

define spir_kernel void @poison(i1 %c) {
  %a = alloca %struct
  %fp = select i1 %c, ptr @callee, ptr poison
  call spir_func void %fp(ptr byval(%struct) %a)
  ret void
}

define spir_kernel void @defined_later(i1 %c) {
  %a = alloca %struct
  %fp = select i1 %c, ptr @later, ptr null
  call spir_func void %fp(ptr byval(%struct) %a)
  ret void
}

define spir_func void @later(ptr byval(%struct) %p) {
  ret void
}
