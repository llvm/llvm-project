; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8,+SPV_EXT_long_vector %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_float8,+SPV_EXT_long_vector %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: OpCapability LongVectorEXT
; CHECK-DAG: OpCapability Float8EXT
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16{{$}}
; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#E4M3:]] = OpTypeFloat 8 4214
; CHECK-DAG: %[[#E5M2:]] = OpTypeFloat 8 4215
; CHECK-DAG: %[[#HALFV:]] = OpTypeVectorIdEXT %[[#HALF]] %[[#N:]]
; CHECK-DAG: %[[#I8V:]] = OpTypeVectorIdEXT %[[#I8]] %[[#N]]
; CHECK-DAG: %[[#E4M3V:]] = OpTypeVectorIdEXT %[[#E4M3]] %[[#N]]
; CHECK-DAG: %[[#E5M2V:]] = OpTypeVectorIdEXT %[[#E5M2]] %[[#N]]

; CHECK-LABEL: Begin function half_to_e4m3{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALFV]]
; CHECK: %[[#C:]] = OpFConvert %[[#E4M3V]] %[[#X]]
; CHECK: OpBitcast %[[#I8V]] %[[#C]]
define spir_func <5 x i8> @half_to_e4m3(<5 x half> %x) {
  %r = call <5 x i8> @llvm.convert.to.arbitrary.fp.v5i8.v5f16(<5 x half> %x, metadata !"Float8E4M3FN", metadata !"round.tonearest", i1 false)
  ret <5 x i8> %r
}

; CHECK-LABEL: Begin function e5m2_to_half{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8V]]
; CHECK: %[[#B:]] = OpBitcast %[[#E5M2V]] %[[#X]]
; CHECK: OpFConvert %[[#HALFV]] %[[#B]]
define spir_func <5 x half> @e5m2_to_half(<5 x i8> %x) {
  %r = call <5 x half> @llvm.convert.from.arbitrary.fp.v5f16.v5i8(<5 x i8> %x, metadata !"Float8E5M2")
  ret <5 x half> %r
}
