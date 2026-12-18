; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_untyped_pointers %s -o - | FileCheck %s
; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv64-amd-amdhsa %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_untyped_pointers %s -o - -filetype=obj | spirv-val %}

; The caller is lowered first, with the i8 GEP using i8 as the element type of
; %p. The element type of @get's return value (and so of %p) is only deduced
; afterwards, from its argument. The already-lowered GEP must keep i8 as the
; Base Type of its access chain (stride 1), not the re-deduced struct type
; (stride = sizeof(%struct.S)).

; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#S:]] = OpTypeStruct %[[#]]
; CHECK-DAG: %[[#OFF:]] = OpConstant %[[#]] 20544
; CHECK: %[[#P:]] = OpFunctionCall %[[#]] %[[#]] %[[#]]
; CHECK-NOT: OpUntypedInBoundsPtrAccessChainKHR %[[#]] %[[#S]]
; CHECK: OpUntypedInBoundsPtrAccessChainKHR %[[#]] %[[#I8]] %[[#]] %[[#OFF]]

%struct.S = type { [20552 x i8] }

@storage = external addrspace(3) global %struct.S

define spir_func ptr addrspace(4) @caller() {
  %p = call spir_func ptr addrspace(4) @get(ptr addrspace(4) addrspacecast (ptr addrspace(3) @storage to ptr addrspace(4)))
  %f = getelementptr inbounds i8, ptr addrspace(4) %p, i64 20544
  ret ptr addrspace(4) %f
}

define spir_func ptr addrspace(4) @get(ptr addrspace(4) %x) {
  ret ptr addrspace(4) %x
}
