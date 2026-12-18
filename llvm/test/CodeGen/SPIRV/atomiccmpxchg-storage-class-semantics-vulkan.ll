; Vulkan cmpxchg counterpart of atomicrmw-storage-class-semantics-vulkan.ll;
; see that file for the VUID this fixes.

; RUN: llc -O0 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - | FileCheck %s --check-prefixes=CHECK,NO-SC-BIT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK-DAG: %[[#Int:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#Workgroup:]] = OpConstant %[[#Int]] 2

; WorkgroupMemory bit (256) must not appear on either semantics operand.
; NOT-only prefix, since the constants precede the atomics.
; NO-SC-BIT-NOT: OpConstant %[[#Int]] 256

@gs = external hidden addrspace(3) global i32, align 4

define void @cmpxchg() #0 {
  ; CHECK: OpAtomicCompareExchange %[[#Int]] %[[#]] %[[#Workgroup]] %[[#]] %[[#]] %[[#]] %[[#]]
  %pair = cmpxchg ptr addrspace(3) @gs, i32 0, i32 1 syncscope("workgroup") monotonic monotonic
  call void @cmpxchg_param(ptr addrspace(3) @gs)
  ret void
}

define internal void @cmpxchg_param(ptr addrspace(3) %p) {
  ; CHECK: OpAtomicCompareExchange %[[#Int]] %[[#]] %[[#Workgroup]] %[[#]] %[[#]] %[[#]] %[[#]]
  %pair = cmpxchg ptr addrspace(3) %p, i32 0, i32 1 syncscope("workgroup") monotonic monotonic
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }
