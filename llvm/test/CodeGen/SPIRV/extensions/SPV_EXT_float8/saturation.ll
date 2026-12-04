; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8,+SPV_KHR_bfloat16 %s -o - | FileCheck %s --implicit-check-not=SaturatedToLargestFloat8NormalConversionEXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8,+SPV_KHR_bfloat16 %s -o - -filetype=obj | spirv-val %}

; The decoration applies to the conversion, not to the bitcast of its result.

; CHECK-DAG: OpDecorate %[[#SAT1:]] SaturatedToLargestFloat8NormalConversionEXT
; CHECK-DAG: OpDecorate %[[#SAT2:]] SaturatedToLargestFloat8NormalConversionEXT
; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I8V:]] = OpTypeVector %[[#I8]] 4
; CHECK-DAG: %[[#E4M3:]] = OpTypeFloat 8 4214
; CHECK-DAG: %[[#E5M2:]] = OpTypeFloat 8 4215
; CHECK-DAG: %[[#E5M2V:]] = OpTypeVector %[[#E5M2]] 4

; CHECK-LABEL: Begin function half_to_e4m3_sat{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter
; CHECK: %[[#SAT1]] = OpFConvert %[[#E4M3]] %[[#X]]
; CHECK: %[[#]] = OpBitcast %[[#I8]] %[[#SAT1]]
define spir_func i8 @half_to_e4m3_sat(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E4M3FN", metadata !"round.tonearest", i1 true)
  ret i8 %r
}

; CHECK-LABEL: Begin function bf16_to_e5m2_sat_vec{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter
; CHECK: %[[#SAT2]] = OpFConvert %[[#E5M2V]] %[[#X]]
; CHECK: %[[#]] = OpBitcast %[[#I8V]] %[[#SAT2]]
define spir_func <4 x i8> @bf16_to_e5m2_sat_vec(<4 x bfloat> %x) {
  %r = call <4 x i8> @llvm.convert.to.arbitrary.fp.v4i8.v4bf16(<4 x bfloat> %x, metadata !"Float8E5M2", metadata !"round.tonearest", i1 true)
  ret <4 x i8> %r
}

; CHECK-LABEL: Begin function half_to_e5m2_nosat{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter
; CHECK: %[[#C:]] = OpFConvert %[[#E5M2]] %[[#X]]
; CHECK: %[[#]] = OpBitcast %[[#I8]] %[[#C]]
define spir_func i8 @half_to_e5m2_nosat(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E5M2", metadata !"round.tonearest", i1 false)
  ret i8 %r
}
