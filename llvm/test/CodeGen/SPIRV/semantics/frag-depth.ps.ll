; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-pixel %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-pixel %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; SV_Depth, SV_DepthLessEqual and SV_DepthGreaterEqual are lowered to a store to
; the FragDepth built-in. Writing it requires the DepthReplacing execution mode,
; and SV_DepthGreaterEqual also declares DepthGreater.

; CHECK-DAG: OpEntryPoint Fragment %[[#MAIN:]] "main"
; CHECK-DAG: OpExecutionMode %[[#MAIN]] DepthReplacing
; CHECK-DAG: OpExecutionMode %[[#MAIN]] DepthGreater
; CHECK-DAG: OpDecorate %[[#DEPTH:]] BuiltIn FragDepth
; CHECK-DAG: %[[#FLOAT:]] = OpTypeFloat 32
; CHECK-DAG: %[[#PTR:]] = OpTypePointer Output %[[#FLOAT]]
; CHECK-DAG: %[[#DEPTH]] = OpVariable %[[#PTR]] Output

@SV_DepthGreaterEqual = external hidden thread_local addrspace(8) global float, !spirv.Decorations !0

define void @main() #0 {
entry:
; CHECK: OpStore %[[#DEPTH]] %[[#]]
  store float 5.000000e-01, ptr addrspace(8) @SV_DepthGreaterEqual, align 4
  ret void
}

attributes #0 = { "hlsl.shader"="pixel" }

!spirv.ExecutionMode = !{!2, !3}
!0 = !{!1}
!1 = !{i32 11, i32 22}
!2 = !{ptr @main, i32 12}
!3 = !{ptr @main, i32 14}
