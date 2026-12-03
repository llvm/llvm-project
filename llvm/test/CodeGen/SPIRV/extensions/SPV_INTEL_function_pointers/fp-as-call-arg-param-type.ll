; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - | FileCheck %s

; A call that takes a function as an argument is not a call site of that
; function, so its operands must not be used to deduce the pointee types of the
; function's parameters. Here the unused parameter of @bar keeps the default i8
; pointee instead of becoming a pointer to the type of @bar.

; TODO: spirv-val fails because @bar is passed to @foo as a CodeSectionINTEL
; pointer, but the type of @foo's parameter is a Function pointer.
; RUNx: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#Void:]] = OpTypeVoid
; CHECK-DAG: %[[#PtrI8:]] = OpTypePointer Generic %[[#I8]]
; CHECK-DAG: %[[#BarTy:]] = OpTypeFunction %[[#Void]] %[[#PtrI8]] %[[#I32]]
; CHECK-DAG: %[[#BarPtrTy:]] = OpTypePointer CodeSectionINTEL %[[#BarTy]]
; CHECK-DAG: %[[#]] = OpConstantFunctionPointerINTEL %[[#BarPtrTy]] %[[#Bar:]]
; CHECK: %[[#Bar]] = OpFunction %[[#Void]] None %[[#BarTy]]

define spir_func void @bar(ptr addrspace(4) %p, i32 %x) {
  ret void
}

declare spir_func void @foo(ptr)

define spir_func void @caller() {
  call spir_func void @foo(ptr @bar)
  ret void
}
