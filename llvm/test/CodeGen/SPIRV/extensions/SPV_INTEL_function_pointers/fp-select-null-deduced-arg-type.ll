; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - -filetype=obj | spirv-val %}

; A select of a function pointer and null or poison must use the type of the
; OpFunction, which uses the deduced pointee types of pointer arguments, and use
; a null or undef of that type directly, also if the function is defined later.
; If the function is defined later and an argument's pointee type is deduced
; only from its body, the select keeps the type it was given before, and the
; function pointer is cast to it, also if a constant uses the function too.

; CHECK-DAG: %[[#Void:]] = OpTypeVoid
; CHECK-DAG: %[[#Struct:]] = OpTypeStruct %[[#]]
; CHECK-DAG: %[[#StructPtr:]] = OpTypePointer Function %[[#Struct]]
; CHECK-DAG: %[[#FunTy:]] = OpTypeFunction %[[#Void]] %[[#StructPtr]]
; CHECK-DAG: %[[#FunPtrTy:]] = OpTypePointer CodeSectionINTEL %[[#FunTy]]
; CHECK-DAG: %[[#Null:]] = OpConstantNull %[[#FunPtrTy]]
; CHECK-DAG: %[[#Undef:]] = OpUndef %[[#FunPtrTy]]
; CHECK-DAG: %[[#FP:]] = OpConstantFunctionPointerINTEL %[[#FunPtrTy]] %[[#Callee:]]
; CHECK-DAG: %[[#FPLater:]] = OpConstantFunctionPointerINTEL %[[#FunPtrTy]] %[[#Later:]]
; CHECK-DAG: %[[#Char:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#CharPtr:]] = OpTypePointer Function %[[#Char]]
; CHECK-DAG: %[[#OldFunTy:]] = OpTypeFunction %[[#Void]] %[[#CharPtr]]
; CHECK-DAG: %[[#OldFunPtrTy:]] = OpTypePointer CodeSectionINTEL %[[#OldFunTy]]
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#I32Ptr:]] = OpTypePointer Function %[[#I32]]
; CHECK-DAG: %[[#BodyFunTy:]] = OpTypeFunction %[[#Void]] %[[#I32Ptr]]
; CHECK-DAG: %[[#BodyFunPtrTy:]] = OpTypePointer CodeSectionINTEL %[[#BodyFunTy]]
; CHECK-DAG: %[[#FPBody:]] = OpConstantFunctionPointerINTEL %[[#BodyFunPtrTy]] %[[#BodyLater:]]
; CHECK-DAG: %[[#FPUsed:]] = OpConstantFunctionPointerINTEL %[[#BodyFunPtrTy]] %[[#UsedLater:]]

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

; CHECK-LABEL: ; -- Begin function body_defined_later
; CHECK: %[[#Cast:]] = OpBitcast %[[#OldFunPtrTy]] %[[#FPBody]]
; CHECK: %[[#Sel:]] = OpSelect %[[#OldFunPtrTy]] %[[#]] %[[#Cast]] %[[#]]
; CHECK: %[[#SelCast:]] = OpBitcast %[[#BodyFunPtrTy]] %[[#Sel]]
; CHECK: OpFunctionPointerCallINTEL %[[#Void]] %[[#SelCast]] %[[#]]

; CHECK-LABEL: ; -- Begin function used_by_constant
; CHECK: %[[#Cast:]] = OpBitcast %[[#OldFunPtrTy]] %[[#FPUsed]]
; CHECK: %[[#Sel:]] = OpSelect %[[#OldFunPtrTy]] %[[#]] %[[#Cast]] %[[#]]
; CHECK: %[[#SelCast:]] = OpBitcast %[[#BodyFunPtrTy]] %[[#Sel]]
; CHECK: OpFunctionPointerCallINTEL %[[#Void]] %[[#SelCast]] %[[#]]

; CHECK: %[[#Later]] = OpFunction %[[#Void]] None %[[#FunTy]]
; CHECK: %[[#BodyLater]] = OpFunction %[[#Void]] None %[[#BodyFunTy]]
; CHECK: %[[#UsedLater]] = OpFunction %[[#Void]] None %[[#BodyFunTy]]

%struct = type { ptr }

@llvm.used = appending global [1 x ptr] [ptr @used_later], section "llvm.metadata"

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

define spir_kernel void @body_defined_later(i1 %c) {
  %a = alloca i32
  %fp = select i1 %c, ptr @body_later, ptr null
  call spir_func void %fp(ptr %a)
  ret void
}

define spir_kernel void @used_by_constant(i1 %c) {
  %a = alloca i32
  %fp = select i1 %c, ptr @used_later, ptr null
  call spir_func void %fp(ptr %a)
  ret void
}

define spir_func void @later(ptr byval(%struct) %p) {
  ret void
}

define spir_func void @body_later(ptr %p) {
  store i32 1, ptr %p
  ret void
}

define spir_func void @used_later(ptr %p) {
  store i32 1, ptr %p
  ret void
}
