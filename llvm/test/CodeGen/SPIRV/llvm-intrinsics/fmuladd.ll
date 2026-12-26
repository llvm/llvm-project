; llvm.fmuladd allows, but does not require, fusing. For OpenCL environments it
; must be lowered to OpenCL.std mad, which has the same semantics, and not to
; OpenCL.std fma, which requires fusing. This matches SPIRV-LLVM-Translator.
; Shader environments are covered by hlsl-intrinsics/fmad.ll.

; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv32-unknown-unknown %s -o - | FileCheck %s --implicit-check-not=fma --implicit-check-not=FmaKHR
; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --implicit-check-not=fma --implicit-check-not=FmaKHR
; RUN: llc -verify-machineinstrs -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s --implicit-check-not=fma --implicit-check-not=FmaKHR
; RUN: llc -verify-machineinstrs -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_fma %s -o - | FileCheck %s --implicit-check-not=fma --implicit-check-not=FmaKHR
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown %s -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#OCL:]] = OpExtInstImport "OpenCL.std"
; CHECK-DAG: OpDecorate %[[#FAST:]] FPFastMathMode NotNaN|NotInf
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16
; CHECK-DAG: %[[#FLOAT:]] = OpTypeFloat 32
; CHECK-DAG: %[[#DOUBLE:]] = OpTypeFloat 64
; CHECK-DAG: %[[#V4FLOAT:]] = OpTypeVector %[[#FLOAT]] 4
; CHECK-DAG: %[[#V2DOUBLE:]] = OpTypeVector %[[#DOUBLE]] 2

; CHECK-LABEL: = OpFunction %
; CHECK: %[[#A:]] = OpFunctionParameter %[[#HALF]]
; CHECK: %[[#B:]] = OpFunctionParameter %[[#HALF]]
; CHECK: %[[#C:]] = OpFunctionParameter %[[#HALF]]
; CHECK: OpExtInst %[[#HALF]] %[[#OCL]] mad %[[#A]] %[[#B]] %[[#C]]
define spir_func half @test_half(half %a, half %b, half %c) {
entry:
  %r = call half @llvm.fmuladd.f16(half %a, half %b, half %c)
  ret half %r
}

; CHECK-LABEL: = OpFunction %
; CHECK: %[[#A:]] = OpFunctionParameter %[[#FLOAT]]
; CHECK: %[[#B:]] = OpFunctionParameter %[[#FLOAT]]
; CHECK: %[[#C:]] = OpFunctionParameter %[[#FLOAT]]
; CHECK: OpExtInst %[[#FLOAT]] %[[#OCL]] mad %[[#A]] %[[#B]] %[[#C]]
define spir_func float @test_float(float %a, float %b, float %c) {
entry:
  %r = call float @llvm.fmuladd.f32(float %a, float %b, float %c)
  ret float %r
}

; CHECK-LABEL: = OpFunction %
; CHECK: %[[#A:]] = OpFunctionParameter %[[#DOUBLE]]
; CHECK: %[[#B:]] = OpFunctionParameter %[[#DOUBLE]]
; CHECK: %[[#C:]] = OpFunctionParameter %[[#DOUBLE]]
; CHECK: OpExtInst %[[#DOUBLE]] %[[#OCL]] mad %[[#A]] %[[#B]] %[[#C]]
define spir_func double @test_double(double %a, double %b, double %c) {
entry:
  %r = call double @llvm.fmuladd.f64(double %a, double %b, double %c)
  ret double %r
}

; CHECK-LABEL: = OpFunction %
; CHECK: %[[#A:]] = OpFunctionParameter %[[#V4FLOAT]]
; CHECK: %[[#B:]] = OpFunctionParameter %[[#V4FLOAT]]
; CHECK: %[[#C:]] = OpFunctionParameter %[[#V4FLOAT]]
; CHECK: OpExtInst %[[#V4FLOAT]] %[[#OCL]] mad %[[#A]] %[[#B]] %[[#C]]
define spir_func <4 x float> @test_v4float(<4 x float> %a, <4 x float> %b, <4 x float> %c) {
entry:
  %r = call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %a, <4 x float> %b, <4 x float> %c)
  ret <4 x float> %r
}

; CHECK-LABEL: = OpFunction %
; CHECK: %[[#A:]] = OpFunctionParameter %[[#V2DOUBLE]]
; CHECK: %[[#B:]] = OpFunctionParameter %[[#V2DOUBLE]]
; CHECK: %[[#C:]] = OpFunctionParameter %[[#V2DOUBLE]]
; CHECK: OpExtInst %[[#V2DOUBLE]] %[[#OCL]] mad %[[#A]] %[[#B]] %[[#C]]
define spir_func <2 x double> @test_v2double(<2 x double> %a, <2 x double> %b, <2 x double> %c) {
entry:
  %r = call <2 x double> @llvm.fmuladd.v2f64(<2 x double> %a, <2 x double> %b, <2 x double> %c)
  ret <2 x double> %r
}

; Fast-math flags on llvm.fmuladd are kept on the mad.
; CHECK-LABEL: = OpFunction %
; CHECK: %[[#FAST]] = OpExtInst %[[#FLOAT]] %[[#OCL]] mad
define spir_func float @test_fast_math_flags(float %a, float %b, float %c) {
entry:
  %r = call nnan ninf float @llvm.fmuladd.f32(float %a, float %b, float %c)
  ret float %r
}

