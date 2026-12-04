; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8,+SPV_KHR_bfloat16 %s -o - | FileCheck %s --implicit-check-not=SaturatedToLargestFloat8NormalConversionEXT --implicit-check-not=FPRoundingMode
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8,+SPV_KHR_bfloat16 %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: OpCapability Float8EXT
; CHECK-DAG: OpExtension "SPV_EXT_float8"

; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I8V:]] = OpTypeVector %[[#I8]] 8
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16{{$}}
; CHECK-DAG: %[[#HALFV:]] = OpTypeVector %[[#HALF]] 8
; CHECK-DAG: %[[#BF16:]] = OpTypeFloat 16 0
; CHECK-DAG: %[[#BF16V:]] = OpTypeVector %[[#BF16]] 8
; CHECK-DAG: %[[#FLOAT:]] = OpTypeFloat 32{{$}}
; CHECK-DAG: %[[#DOUBLE:]] = OpTypeFloat 64{{$}}
; CHECK-DAG: %[[#E4M3:]] = OpTypeFloat 8 4214
; CHECK-DAG: %[[#E4M3V:]] = OpTypeVector %[[#E4M3]] 8
; CHECK-DAG: %[[#E5M2:]] = OpTypeFloat 8 4215
; CHECK-DAG: %[[#E5M2V:]] = OpTypeVector %[[#E5M2]] 8

; CHECK-LABEL: Begin function half_to_e4m3{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALF]]
; CHECK: %[[#C:]] = OpFConvert %[[#E4M3]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func i8 @half_to_e4m3(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E4M3FN", metadata !"round.tonearest", i1 false)
  ret i8 %r
}

; CHECK-LABEL: Begin function half_to_e5m2{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALF]]
; CHECK: %[[#C:]] = OpFConvert %[[#E5M2]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func i8 @half_to_e5m2(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E5M2", metadata !"round.tonearest", i1 false)
  ret i8 %r
}

; CHECK-LABEL: Begin function bf16_to_e4m3{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#BF16]]
; CHECK: %[[#C:]] = OpFConvert %[[#E4M3]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func i8 @bf16_to_e4m3(bfloat %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.bf16(bfloat %x, metadata !"Float8E4M3FN", metadata !"round.tonearest", i1 false)
  ret i8 %r
}

; CHECK-LABEL: Begin function bf16_to_e5m2{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#BF16]]
; CHECK: %[[#C:]] = OpFConvert %[[#E5M2]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func i8 @bf16_to_e5m2(bfloat %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.bf16(bfloat %x, metadata !"Float8E5M2", metadata !"round.tonearest", i1 false)
  ret i8 %r
}

; CHECK-LABEL: Begin function e4m3_to_half{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8]]
; CHECK: %[[#C:]] = OpBitcast %[[#E4M3]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#HALF]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func half @e4m3_to_half(i8 %x) {
  %r = call half @llvm.convert.from.arbitrary.fp.f16.i8(i8 %x, metadata !"Float8E4M3FN")
  ret half %r
}

; CHECK-LABEL: Begin function e5m2_to_half{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8]]
; CHECK: %[[#C:]] = OpBitcast %[[#E5M2]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#HALF]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func half @e5m2_to_half(i8 %x) {
  %r = call half @llvm.convert.from.arbitrary.fp.f16.i8(i8 %x, metadata !"Float8E5M2")
  ret half %r
}

; CHECK-LABEL: Begin function e4m3_to_bf16{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8]]
; CHECK: %[[#C:]] = OpBitcast %[[#E4M3]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#BF16]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func bfloat @e4m3_to_bf16(i8 %x) {
  %r = call bfloat @llvm.convert.from.arbitrary.fp.bf16.i8(i8 %x, metadata !"Float8E4M3FN")
  ret bfloat %r
}

; CHECK-LABEL: Begin function e5m2_to_bf16{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8]]
; CHECK: %[[#C:]] = OpBitcast %[[#E5M2]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#BF16]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func bfloat @e5m2_to_bf16(i8 %x) {
  %r = call bfloat @llvm.convert.from.arbitrary.fp.bf16.i8(i8 %x, metadata !"Float8E5M2")
  ret bfloat %r
}

; CHECK-LABEL: Begin function half_to_e4m3_vec{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALFV]]
; CHECK: %[[#C:]] = OpFConvert %[[#E4M3V]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8V]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <8 x i8> @half_to_e4m3_vec(<8 x half> %x) {
  %r = call <8 x i8> @llvm.convert.to.arbitrary.fp.v8i8.v8f16(<8 x half> %x, metadata !"Float8E4M3FN", metadata !"round.tonearest", i1 false)
  ret <8 x i8> %r
}

; CHECK-LABEL: Begin function bf16_to_e5m2_vec{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#BF16V]]
; CHECK: %[[#C:]] = OpFConvert %[[#E5M2V]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8V]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <8 x i8> @bf16_to_e5m2_vec(<8 x bfloat> %x) {
  %r = call <8 x i8> @llvm.convert.to.arbitrary.fp.v8i8.v8bf16(<8 x bfloat> %x, metadata !"Float8E5M2", metadata !"round.tonearest", i1 false)
  ret <8 x i8> %r
}

; CHECK-LABEL: Begin function e5m2_to_half_vec{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8V]]
; CHECK: %[[#C:]] = OpBitcast %[[#E5M2V]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#HALFV]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <8 x half> @e5m2_to_half_vec(<8 x i8> %x) {
  %r = call <8 x half> @llvm.convert.from.arbitrary.fp.v8f16.v8i8(<8 x i8> %x, metadata !"Float8E5M2")
  ret <8 x half> %r
}

; CHECK-LABEL: Begin function e4m3_to_bf16_vec{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8V]]
; CHECK: %[[#C:]] = OpBitcast %[[#E4M3V]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#BF16V]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <8 x bfloat> @e4m3_to_bf16_vec(<8 x i8> %x) {
  %r = call <8 x bfloat> @llvm.convert.from.arbitrary.fp.v8bf16.v8i8(<8 x i8> %x, metadata !"Float8E4M3FN")
  ret <8 x bfloat> %r
}

; Wider partners are converted directly, without an intermediate rounding.

; CHECK-LABEL: Begin function float_to_e4m3{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#FLOAT]]
; CHECK: %[[#C:]] = OpFConvert %[[#E4M3]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func i8 @float_to_e4m3(float %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f32(float %x, metadata !"Float8E4M3FN", metadata !"round.tonearest", i1 false)
  ret i8 %r
}

; CHECK-LABEL: Begin function e5m2_to_double{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8]]
; CHECK: %[[#C:]] = OpBitcast %[[#E5M2]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#DOUBLE]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func double @e5m2_to_double(i8 %x) {
  %r = call double @llvm.convert.from.arbitrary.fp.f64.i8(i8 %x, metadata !"Float8E5M2")
  ret double %r
}
