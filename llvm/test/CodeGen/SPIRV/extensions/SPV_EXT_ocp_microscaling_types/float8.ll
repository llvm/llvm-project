; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_EXT_float8 %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_EXT_float8 %s -o - -filetype=obj | spirv-val %}

; E2M1 to E4M3 and E5M2 go through half; both conversions are exact.

; CHECK-DAG: OpCapability Float4EXT
; CHECK-DAG: OpCapability Float8EXT
; CHECK-DAG: OpExtension "SPV_EXT_ocp_microscaling_types"
; CHECK-DAG: OpExtension "SPV_EXT_float8"

; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I8V2:]] = OpTypeVector %[[#I8]] 2
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16{{$}}
; CHECK-DAG: %[[#HALFV2:]] = OpTypeVector %[[#HALF]] 2
; CHECK-DAG: %[[#E2M1:]] = OpTypeFloat 4 4225
; CHECK-DAG: %[[#E2M1V2:]] = OpTypeVector %[[#E2M1]] 2
; CHECK-DAG: %[[#E4M3:]] = OpTypeFloat 8 4214
; CHECK-DAG: %[[#E4M3V2:]] = OpTypeVector %[[#E4M3]] 2
; CHECK-DAG: %[[#E5M2:]] = OpTypeFloat 8 4215
; CHECK-DAG: %[[#E5M2V2:]] = OpTypeVector %[[#E5M2]] 2

; CHECK-LABEL: Begin function e2m1_to_e4m3{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8]]
; CHECK: %[[#A:]] = OpBitcast %[[#E2M1V2]] %[[#X]]
; CHECK: %[[#H:]] = OpFConvert %[[#HALFV2]] %[[#A]]
; CHECK: %[[#B:]] = OpFConvert %[[#E4M3V2]] %[[#H]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8V2]] %[[#B]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <2 x i8> @e2m1_to_e4m3(i8 %x) {
  %v = bitcast i8 %x to <2 x i4>
  %h = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  %r = call <2 x i8> @llvm.convert.to.arbitrary.fp.v2i8.v2f16(<2 x half> %h, metadata !"Float8E4M3FN", metadata !"round.tonearest", i1 false)
  ret <2 x i8> %r
}

; CHECK-LABEL: Begin function e2m1_to_e5m2{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8]]
; CHECK: %[[#A:]] = OpBitcast %[[#E2M1V2]] %[[#X]]
; CHECK: %[[#H:]] = OpFConvert %[[#HALFV2]] %[[#A]]
; CHECK: %[[#B:]] = OpFConvert %[[#E5M2V2]] %[[#H]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8V2]] %[[#B]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <2 x i8> @e2m1_to_e5m2(i8 %x) {
  %v = bitcast i8 %x to <2 x i4>
  %h = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  %r = call <2 x i8> @llvm.convert.to.arbitrary.fp.v2i8.v2f16(<2 x half> %h, metadata !"Float8E5M2", metadata !"round.tonearest", i1 false)
  ret <2 x i8> %r
}
