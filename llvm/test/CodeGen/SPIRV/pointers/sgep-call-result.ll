; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv-pc-vulkan1.3-library %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-pc-vulkan1.3-library %s -o - -filetype=obj | spirv-val %}

; The structured GEP on %p is lowered before @get retypes %p.

%struct.Outer = type { [2 x i32], i32 }

@buffer = external addrspace(11) global %struct.Outer

; CHECK-DAG: %[[#int:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#ptr_sb_int:]] = OpTypePointer StorageBuffer %[[#int]]
; CHECK-DAG: %[[#idx_0:]] = OpConstant %[[#int]] 0
; CHECK-DAG: %[[#idx_1:]] = OpConstant %[[#int]] 1

define spir_func void @sgep_on_call_result() convergent {
entry:
  %0 = call token @llvm.experimental.convergence.entry()
  ; Enables VariablePointersStorageBuffer, needed for @get to return a pointer.
  %slot = alloca ptr addrspace(11)
  %q = load volatile ptr addrspace(11), ptr %slot
  %p = call spir_func ptr addrspace(11) @get()
  ; CHECK: %[[#p:]] = OpFunctionCall

  %f = call ptr addrspace(11) (ptr addrspace(11), ...) @llvm.structured.gep.p11(ptr addrspace(11) elementtype(%struct.Outer) %p, i32 1)
  ; CHECK: %[[#f:]] = OpInBoundsAccessChain %[[#ptr_sb_int]] %[[#p]] %[[#idx_1]]

  %v = load i32, ptr addrspace(11) %p
  ; CHECK: %[[#a:]] = OpAccessChain %[[#ptr_sb_int]] %[[#p]] %[[#idx_0]] %[[#idx_0]]
  ; CHECK: %[[#v:]] = OpLoad %[[#int]] %[[#a]]

  store i32 %v, ptr addrspace(11) %f
  ; CHECK: OpStore %[[#f]] %[[#v]]

  ret void
}

define internal spir_func ptr addrspace(11) @get() {
  ret ptr addrspace(11) @buffer
}

declare token @llvm.experimental.convergence.entry()
declare ptr addrspace(11) @llvm.structured.gep.p11(ptr addrspace(11), ...)
