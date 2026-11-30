; RUN: split-file %s %t
; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-vertex %t/vertex.ll -o - | FileCheck %s --check-prefix=VS
; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-pixel %t/pixel.ll -o - | FileCheck %s --check-prefix=PS --implicit-check-not=OpExtension
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %t/vertex.ll -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-pixel %t/pixel.ll -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; SV_CullDistance is lowered to the CullDistance built-in, a float array that
; requires the CullDistance capability. The backend prints the built-in as
; CullDistanceVariable to keep it distinct from the capability.

; VS-DAG: OpCapability CullDistance
; VS-DAG: OpDecorate %[[#CULL:]] BuiltIn CullDistanceVariable
; VS-DAG: %[[#FLOAT:]] = OpTypeFloat 32
; VS-DAG: %[[#ARRAY:]] = OpTypeArray %[[#FLOAT]] %[[#]]
; VS-DAG: %[[#PTR:]] = OpTypePointer Output %[[#ARRAY]]
; VS-DAG: %[[#CULL]] = OpVariable %[[#PTR]] Output
; VS: OpInBoundsAccessChain %[[#]] %[[#CULL]] %[[#]]

; PS-DAG: OpCapability CullDistance
; PS-DAG: OpDecorate %[[#CULL:]] BuiltIn CullDistanceVariable
; PS-DAG: %[[#FLOAT:]] = OpTypeFloat 32
; PS-DAG: %[[#ARRAY:]] = OpTypeArray %[[#FLOAT]] %[[#]]
; PS-DAG: %[[#PTR:]] = OpTypePointer Input %[[#ARRAY]]
; PS-DAG: %[[#CULL]] = OpVariable %[[#PTR]] Input
; PS: OpInBoundsAccessChain %[[#]] %[[#CULL]] %[[#]]

;--- vertex.ll
@SV_Position = external hidden thread_local addrspace(8) global <4 x float>, !spirv.Decorations !0
@SV_CullDistance = external hidden thread_local addrspace(8) global [2 x float], !spirv.Decorations !2

define void @main() #0 {
entry:
  store <4 x float> zeroinitializer, ptr addrspace(8) @SV_Position, align 16
  %0 = call ptr addrspace(8) (ptr addrspace(8), ...) @llvm.structured.gep.p8(ptr addrspace(8) elementtype([2 x float]) @SV_CullDistance, i32 1)
  store float 1.0, ptr addrspace(8) %0, align 4
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }

!0 = !{!1}
!1 = !{i32 11, i32 0}
!2 = !{!3}
!3 = !{i32 11, i32 4}

;--- pixel.ll
@SV_CullDistance = external hidden thread_local addrspace(7) externally_initialized constant [2 x float], !spirv.Decorations !0
@SV_Target0 = external hidden thread_local addrspace(8) global float, !spirv.Decorations !2

define void @main() #0 {
entry:
  %0 = call ptr addrspace(7) (ptr addrspace(7), ...) @llvm.structured.gep.p7(ptr addrspace(7) elementtype([2 x float]) @SV_CullDistance, i32 1)
  %1 = load float, ptr addrspace(7) %0, align 4
  store float %1, ptr addrspace(8) @SV_Target0, align 4
  ret void
}

attributes #0 = { "hlsl.shader"="pixel" }

!0 = !{!1}
!1 = !{i32 11, i32 4}
!2 = !{!3}
!3 = !{i32 30, i32 0}
