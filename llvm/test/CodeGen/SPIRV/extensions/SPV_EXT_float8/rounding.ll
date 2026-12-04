; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %s -o - | FileCheck %s --implicit-check-not=FPRoundingMode --implicit-check-not=SaturatedToLargestFloat8NormalConversionEXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8 %s -o - -filetype=obj | spirv-val %}

; Round to nearest even is the default and gets no decoration.

; CHECK-DAG: OpDecorate %[[#RTZSAT:]] SaturatedToLargestFloat8NormalConversionEXT
; CHECK-DAG: OpDecorate %[[#RTZSAT]] FPRoundingMode RTZ
; CHECK-DAG: OpDecorate %[[#RTZ:]] FPRoundingMode RTZ
; CHECK-DAG: OpDecorate %[[#RTP:]] FPRoundingMode RTP
; CHECK-DAG: OpDecorate %[[#RTN:]] FPRoundingMode RTN
; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#E4M3:]] = OpTypeFloat 8 4214
; CHECK-DAG: %[[#E5M2:]] = OpTypeFloat 8 4215

; CHECK-LABEL: Begin function rte{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter
; CHECK: %[[#C:]] = OpFConvert %[[#E4M3]] %[[#X]]
; CHECK: %[[#]] = OpBitcast %[[#I8]] %[[#C]]
define spir_func i8 @rte(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E4M3FN", metadata !"round.tonearest", i1 false)
  ret i8 %r
}

; CHECK-LABEL: Begin function rtz{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter
; CHECK: %[[#RTZ]] = OpFConvert %[[#E4M3]] %[[#X]]
; CHECK: %[[#]] = OpBitcast %[[#I8]] %[[#RTZ]]
define spir_func i8 @rtz(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E4M3FN", metadata !"round.towardzero", i1 false)
  ret i8 %r
}

; CHECK-LABEL: Begin function rtp{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter
; CHECK: %[[#RTP]] = OpFConvert %[[#E5M2]] %[[#X]]
; CHECK: %[[#]] = OpBitcast %[[#I8]] %[[#RTP]]
define spir_func i8 @rtp(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E5M2", metadata !"round.upward", i1 false)
  ret i8 %r
}

; CHECK-LABEL: Begin function rtn{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter
; CHECK: %[[#RTN]] = OpFConvert %[[#E5M2]] %[[#X]]
; CHECK: %[[#]] = OpBitcast %[[#I8]] %[[#RTN]]
define spir_func i8 @rtn(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E5M2", metadata !"round.downward", i1 false)
  ret i8 %r
}

; CHECK-LABEL: Begin function rtz_sat{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter
; CHECK: %[[#RTZSAT]] = OpFConvert %[[#E4M3]] %[[#X]]
; CHECK: %[[#]] = OpBitcast %[[#I8]] %[[#RTZSAT]]
define spir_func i8 @rtz_sat(half %x) {
  %r = call i8 @llvm.convert.to.arbitrary.fp.i8.f16(half %x, metadata !"Float8E4M3FN", metadata !"round.towardzero", i1 true)
  ret i8 %r
}
