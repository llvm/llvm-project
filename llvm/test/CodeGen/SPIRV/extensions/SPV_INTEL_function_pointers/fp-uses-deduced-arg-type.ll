; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-intel --spirv-ext=+SPV_INTEL_function_pointers %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-intel --spirv-ext=+SPV_INTEL_function_pointers %s -o - -filetype=obj | spirv-val %}

; Uses of a function pointer are typed before the pointee types of the
; function's arguments are deduced, but OpConstantFunctionPointerINTEL must
; point to the type of the OpFunction, which uses them. The constant is cast to
; the type its uses expect.

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1-P9-A0"

; CHECK-DAG: %[[#Void:]] = OpTypeVoid
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#I32Ptr:]] = OpTypePointer Function %[[#I32]]
; CHECK-DAG: %[[#Char:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#CharPtr:]] = OpTypePointer Function %[[#Char]]

; The type of @f and @f2, with the deduced pointee type of %p.
; CHECK-DAG: %[[#FunTy:]] = OpTypeFunction %[[#Void]] %[[#I32Ptr]]
; CHECK-DAG: %[[#FunPtrTy:]] = OpTypePointer CodeSectionINTEL %[[#FunTy]]

; The type the uses of @f and @f2 expect, without the deduced pointee type.
; CHECK-DAG: %[[#UseFunTy:]] = OpTypeFunction %[[#Void]] %[[#CharPtr]]
; CHECK-DAG: %[[#UseFunPtrTy:]] = OpTypePointer CodeSectionINTEL %[[#UseFunTy]]
; CHECK-DAG: %[[#Null:]] = OpConstantNull %[[#UseFunPtrTy]]

; CHECK-DAG: %[[#FP:]] = OpConstantFunctionPointerINTEL %[[#FunPtrTy]] %[[#F:]]
; CHECK-DAG: %[[#Cast:]] = OpSpecConstantOp %[[#UseFunPtrTy]] Bitcast %[[#FP]]
; CHECK-DAG: %[[#FP2:]] = OpConstantFunctionPointerINTEL %[[#FunPtrTy]] %[[#F2:]]
; CHECK-DAG: %[[#Cast2:]] = OpSpecConstantOp %[[#UseFunPtrTy]] Bitcast %[[#FP2]]

; A function returning a pointer, used as a function pointer, returns that
; pointer, not a pointer to its own function type.
; CHECK-DAG: %[[#RetPtrFunTy:]] = OpTypeFunction %[[#CharPtr]] %[[#CharPtr]]
; CHECK-DAG: %[[#RetPtrFunPtrTy:]] = OpTypePointer CodeSectionINTEL %[[#RetPtrFunTy]]
; CHECK-DAG: %[[#RetPtrNull:]] = OpConstantNull %[[#RetPtrFunPtrTy]]
; CHECK-DAG: %[[#FPRetPtr:]] = OpConstantFunctionPointerINTEL %[[#RetPtrFunPtrTy]] %[[#RetPtr:]]

; CHECK-DAG: %[[#G:]] = OpVariable %[[#]] CrossWorkgroup %[[#Cast]]
@g = addrspace(1) global ptr addrspace(9) @f

; CHECK: %[[#F]] = OpFunction %[[#Void]] None %[[#FunTy]] ; -- Begin function f{{$}}
define spir_func void @f(ptr %p) {
  store i32 1, ptr %p
  ret void
}

; CHECK: %[[#F2]] = OpFunction %[[#Void]] None %[[#FunTy]] ; -- Begin function f2{{$}}
define spir_func void @f2(ptr %p) {
  store i32 2, ptr %p
  ret void
}

; CHECK: %[[#RetPtr]] = OpFunction %[[#CharPtr]] None %[[#RetPtrFunTy]] ; -- Begin function ret_ptr{{$}}
define spir_func ptr @ret_ptr(ptr %p) {
  ret ptr %p
}

; CHECK-LABEL: Begin function select_null
; CHECK: OpSelect %[[#UseFunPtrTy]] %[[#]] %[[#Cast]] %[[#Null]]
define spir_func void @select_null(i1 %c, ptr %a) {
  %fp = select i1 %c, ptr addrspace(9) @f, ptr addrspace(9) null
  call spir_func void %fp(ptr %a)
  ret void
}

; CHECK-LABEL: Begin function phi
; CHECK: OpPhi %[[#UseFunPtrTy]] %[[#Cast]] %[[#]] %[[#Cast2]] %[[#]]
define spir_func void @phi(i1 %c, ptr %a) {
entry:
  br i1 %c, label %t, label %m
t:
  br label %m
m:
  %fp = phi ptr addrspace(9) [ @f, %t ], [ @f2, %entry ]
  call spir_func void %fp(ptr %a)
  ret void
}

; CHECK-LABEL: Begin function cmp_null
; CHECK: OpPtrNotEqual %[[#]] %[[#Cast]] %[[#Null]]
define spir_func i1 @cmp_null() {
  %r = icmp ne ptr addrspace(9) @f, null
  ret i1 %r
}

; CHECK-LABEL: Begin function cmp_fns
; CHECK: OpPtrEqual %[[#]] %[[#Cast]] %[[#Cast2]]
define spir_func i1 @cmp_fns() {
  %r = icmp eq ptr addrspace(9) @f, @f2
  ret i1 %r
}

; CHECK-LABEL: Begin function ret_fp
; CHECK: %[[#Sel:]] = OpSelect %[[#UseFunPtrTy]] %[[#]] %[[#Cast]] %[[#Null]]
; CHECK: OpReturnValue %[[#Sel]]
define spir_func ptr addrspace(9) @ret_fp(i1 %c) {
  %fp = select i1 %c, ptr addrspace(9) @f, ptr addrspace(9) null
  ret ptr addrspace(9) %fp
}

; CHECK-LABEL: Begin function select_ret_ptr
; CHECK: %[[#Sel:]] = OpSelect %[[#RetPtrFunPtrTy]] %[[#]] %[[#FPRetPtr]] %[[#RetPtrNull]]
; CHECK: OpFunctionPointerCallINTEL %[[#CharPtr]] %[[#Sel]] %[[#]]
define spir_func void @select_ret_ptr(i1 %c, ptr %a) {
  %fp = select i1 %c, ptr addrspace(9) @ret_ptr, ptr addrspace(9) null
  %r = call spir_func ptr %fp(ptr %a)
  ret void
}

; CHECK-LABEL: Begin function load_global
; CHECK: %[[#Load:]] = OpLoad %[[#UseFunPtrTy]] %[[#G]]
; CHECK: OpFunctionPointerCallINTEL %[[#Void]] %[[#Load]] %[[#]]
define spir_func void @load_global(ptr %a) {
  %fp = load ptr addrspace(9), ptr addrspace(1) @g
  call spir_func void %fp(ptr %a)
  ret void
}

; CHECK-LABEL: Begin function freeze
; CHECK: OpFunctionPointerCallINTEL %[[#Void]] %[[#Cast]] %[[#]]
define spir_func void @freeze(ptr %a) {
  %fp = freeze ptr addrspace(9) @f
  call spir_func void %fp(ptr %a)
  ret void
}
