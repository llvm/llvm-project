; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan \
; RUN:   --spirv-ext=+SPV_AMD_gpu_shader_half_float %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan \
; RUN:   --spirv-ext=+SPV_AMD_gpu_shader_half_float %s -o - -filetype=obj \
; RUN:   | spirv-val --target-env spv1.4 %}
; RUN: not llc -O0 -mtriple=spirv-unknown-vulkan %s -o - 2>&1 | FileCheck %s --check-prefix=ERROR

@color = external addrspace(7) constant half, !spirv.Decorations !0

; CHECK-DAG: OpCapability InterpolationFunction
; CHECK-DAG: OpExtension "SPV_AMD_gpu_shader_half_float"
; CHECK-DAG: %[[#GLSL:]] = OpExtInstImport "GLSL.std.450"
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16
; CHECK-DAG: %[[#COLOR:]] = OpVariable {{.*}} Input
; CHECK: %[[#]] = OpExtInst %[[#HALF]] %[[#GLSL]] InterpolateAtCentroid %[[#COLOR]]

; ERROR: 16-bit centroid interpolation requires SPV_AMD_gpu_shader_half_float
define void @main() #0 {
  %value = call half @llvm.spv.eval.centroid.f16.p7(ptr addrspace(7) @color)
  ret void
}

attributes #0 = { "hlsl.shader"="pixel" }
!0 = !{!1}
!1 = !{i32 30, i32 0}
