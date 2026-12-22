; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_function_pointers %s -o - -filetype=obj | spirv-val %}

; A null or poison selected against a function pointer isn't in the
; CodeSectionINTEL storage class, which OpBitcast can't change, so a null or
; undef of the function pointer type is used directly.

; CHECK-DAG: %[[#Ty:]] = OpTypePointer CodeSectionINTEL %[[#]]
; CHECK-DAG: %[[#Null:]] = OpConstantNull %[[#Ty]]
; CHECK-DAG: %[[#Undef:]] = OpUndef %[[#Ty]]
; CHECK-DAG: %[[#FP:]] = OpSpecConstantOp %[[#Ty]] Bitcast %[[#]]
; CHECK: OpSelect %[[#Ty]] %[[#]] %[[#FP]] %[[#Null]]
; CHECK: OpSelect %[[#Ty]] %[[#]] %[[#FP]] %[[#Undef]]

%struct = type { ptr }

@llvm.used = appending global [1 x ptr] [ptr @callee], section "llvm.metadata"

define spir_kernel void @test(i1 %c) {
  %a = alloca %struct
  %null = select i1 %c, ptr @callee, ptr null
  call spir_func void %null(ptr byval(%struct) %a)
  %poison = select i1 %c, ptr @callee, ptr poison
  call spir_func void %poison(ptr byval(%struct) %a)
  ret void
}

define spir_func void @callee(ptr byval(%struct) %p) {
  ret void
}
