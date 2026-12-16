; RUN: split-file %s %t
; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-vertex -spirv-ext=+SPV_EXT_shader_viewport_index_layer %t/vertex.ll -o - | FileCheck %s --check-prefix=VS
; RUN: not llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %t/vertex.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERROR
; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-pixel %t/pixel.ll -o - | FileCheck %s --check-prefix=PS --implicit-check-not=OpExtension
; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-library %t/no-vertex.ll -o - | FileCheck %s --check-prefix=NOVS --implicit-check-not=OpExtension --implicit-check-not=ShaderViewportIndexLayerEXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex -spirv-ext=+SPV_EXT_shader_viewport_index_layer %t/vertex.ll -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-pixel %t/pixel.ll -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; SV_ViewportArrayIndex is lowered to the ViewportIndex built-in. Writing it
; from a vertex shader requires ShaderViewportIndexLayerEXT, while reading it
; in a fragment shader requires MultiViewport.

; VS-DAG: OpCapability ShaderViewportIndexLayerEXT
; VS-DAG: OpExtension "SPV_EXT_shader_viewport_index_layer"
; VS-DAG: OpDecorate %[[#VP:]] BuiltIn ViewportIndex
; VS-DAG: %[[#VP]] = OpVariable %[[#]] Output
; ERROR: LLVM ERROR: Writing ViewportIndex or Layer requires the following SPIR-V extension: SPV_EXT_shader_viewport_index_layer

; PS-DAG: OpCapability MultiViewport
; PS-DAG: OpDecorate %[[#VP:]] BuiltIn ViewportIndex
; PS-DAG: OpDecorate %[[#VP]] Flat
; PS-DAG: %[[#VP]] = OpVariable %[[#]] Input

; Only vertex and tessellation outputs need ShaderViewportIndexLayerEXT. Any
; other writer, such as a geometry shader, uses MultiViewport. Geometry entry
; points are not supported by the backend yet, so this writes it from a
; function in a module without a vertex or tessellation entry point.
; NOVS-DAG: OpCapability MultiViewport
; NOVS-DAG: OpDecorate %[[#VP:]] BuiltIn ViewportIndex
; NOVS-DAG: %[[#VP]] = OpVariable %[[#]] Output

;--- vertex.ll
@SV_Position = external hidden thread_local addrspace(8) global <4 x float>, !spirv.Decorations !0
@SV_ViewportArrayIndex = external hidden thread_local addrspace(8) global i32, !spirv.Decorations !2

define void @main() #0 {
entry:
  store <4 x float> zeroinitializer, ptr addrspace(8) @SV_Position, align 16
  store i32 1, ptr addrspace(8) @SV_ViewportArrayIndex, align 4
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }

!0 = !{!1}
!1 = !{i32 11, i32 0}
!2 = !{!3, !4}
!3 = !{i32 11, i32 10}
!4 = !{i32 14}

;--- pixel.ll
@SV_ViewportArrayIndex = external hidden thread_local addrspace(7) externally_initialized constant i32, !spirv.Decorations !0
@SV_Target0 = external hidden thread_local addrspace(8) global float, !spirv.Decorations !3

define void @main() #0 {
entry:
  %0 = load i32, ptr addrspace(7) @SV_ViewportArrayIndex, align 4
  %1 = uitofp i32 %0 to float
  store float %1, ptr addrspace(8) @SV_Target0, align 4
  ret void
}

attributes #0 = { "hlsl.shader"="pixel" }

!0 = !{!1, !2}
!1 = !{i32 11, i32 10}
!2 = !{i32 14}
!3 = !{!4}
!4 = !{i32 30, i32 0}

;--- no-vertex.ll
@SV_ViewportArrayIndex = external hidden thread_local addrspace(8) global i32, !spirv.Decorations !0

define void @write_viewport() {
entry:
  store i32 1, ptr addrspace(8) @SV_ViewportArrayIndex, align 4
  ret void
}

!0 = !{!1}
!1 = !{i32 11, i32 10}
