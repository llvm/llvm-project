; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan %s -o - -filetype=obj | spirv-val --target-env spv1.4 %}

@color = external addrspace(7) constant <4 x float>, !spirv.Decorations !0
@matrix = external addrspace(7) constant [2 x <3 x float>], !spirv.Decorations !2

; CHECK-DAG: OpCapability InterpolationFunction
; CHECK-DAG: %[[#GLSL:]] = OpExtInstImport "GLSL.std.450"
; CHECK-DAG: %[[#FLOAT:]] = OpTypeFloat 32
; CHECK-DAG: %[[#VEC:]] = OpTypeVector %[[#FLOAT]] 4
; CHECK-DAG: %[[#COLOR:]] = OpVariable {{.*}} Input

; CHECK: %[[#]] = OpExtInst %[[#VEC]] %[[#GLSL]] InterpolateAtCentroid %[[#COLOR]]
; CHECK: %[[#FIRST:]] = OpAccessChain {{.*}} %[[#COLOR]]
; CHECK: %[[#]] = OpExtInst %[[#FLOAT]] %[[#GLSL]] InterpolateAtCentroid %[[#FIRST]]
; CHECK: %[[#SECOND:]] = OpAccessChain {{.*}} %[[#COLOR]]
; CHECK: %[[#]] = OpExtInst %[[#FLOAT]] %[[#GLSL]] InterpolateAtCentroid %[[#SECOND]]
define void @main() #0 {
  %value = call <4 x float> @llvm.spv.eval.centroid.v4f32.p7(ptr addrspace(7) @color)
  %first = call float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7) @color)
  %second = call float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7) getelementptr (i8, ptr addrspace(7) @color, i32 4))
  %matrix.first = call float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7) @matrix)
  ret void
}

attributes #0 = { "hlsl.shader"="pixel" }
!0 = !{!1}
!1 = !{i32 30, i32 0}
!2 = !{!3}
!3 = !{i32 30, i32 1}
