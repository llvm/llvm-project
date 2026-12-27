; Vulkan cmpxchg counterpart of atomicrmw-storage-class-semantics-vulkan.ll;
; see that file for the VUID this fixes.

; RUN: llc -O0 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK-DAG: %[[#Int:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#Workgroup:]] = OpConstant %[[#Int]] 2
; CHECK-DAG: %[[#PtrTy:]] = OpTypePointer Workgroup %[[#Int]]

@gs = external hidden addrspace(3) global i32, align 4

; The pointer crosses a call, so its pointee must be i32, not the { i32, i1 } result.
define internal spir_func void @cmpxchg(ptr addrspace(3) %p) {
  ; CHECK: %[[#P:]] = OpFunctionParameter %[[#PtrTy]]
  ; WorkgroupMemory bit (256) must not appear on either semantics operand.
  ; CHECK: OpAtomicCompareExchange %[[#Int]] %[[#P]] %[[#Workgroup]] %[[#]] %[[#]] %[[#]] %[[#]]
  ; CHECK-NOT: OpConstant %[[#Int]] 256
  %pair = cmpxchg ptr addrspace(3) %p, i32 0, i32 1 syncscope("workgroup") monotonic monotonic
  ret void
}

define void @main() #0 {
  call spir_func void @cmpxchg(ptr addrspace(3) @gs)
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }
