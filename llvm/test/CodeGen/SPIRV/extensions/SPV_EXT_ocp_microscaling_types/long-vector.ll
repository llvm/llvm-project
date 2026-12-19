; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_EXT_long_vector %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_EXT_long_vector %s -o - -filetype=obj | spirv-val %}

; The E2M1 vector has the shape of the floating-point operand, not of the
; packing integer.

; CHECK-DAG: OpCapability LongVectorEXT
; CHECK-DAG: OpCapability Float4EXT
; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I8V3:]] = OpTypeVector %[[#I8]] 3
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16{{$}}
; CHECK-DAG: %[[#E2M1:]] = OpTypeFloat 4 4225
; CHECK-DAG: %[[#HALFV:]] = OpTypeVectorIdEXT %[[#HALF]] %[[#N:]]
; CHECK-DAG: %[[#E2M1V:]] = OpTypeVectorIdEXT %[[#E2M1]] %[[#N]]

; CHECK-LABEL: Begin function e2m1_to_half{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8V3]]
; CHECK: %[[#B:]] = OpBitcast %[[#E2M1V]] %[[#X]]
; CHECK: OpFConvert %[[#HALFV]] %[[#B]]
define spir_func <6 x half> @e2m1_to_half(<3 x i8> %x) {
  %v = bitcast <3 x i8> %x to <6 x i4>
  %r = call <6 x half> @llvm.convert.from.arbitrary.fp.v6f16.v6i4(<6 x i4> %v, metadata !"Float4E2M1FN")
  ret <6 x half> %r
}

; CHECK-LABEL: Begin function half_to_e2m1{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALFV]]
; CHECK: %[[#C:]] = OpFConvert %[[#E2M1V]] %[[#X]]
; CHECK: OpBitcast %[[#I8V3]] %[[#C]]
define spir_func <3 x i8> @half_to_e2m1(<6 x half> %x) {
  %v = call <6 x i4> @llvm.convert.to.arbitrary.fp.v6i4.v6f16(<6 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 false)
  %r = bitcast <6 x i4> %v to <3 x i8>
  ret <3 x i8> %r
}
