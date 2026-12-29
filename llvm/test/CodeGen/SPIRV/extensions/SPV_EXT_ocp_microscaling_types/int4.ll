; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_INTEL_int4 %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK-INT4
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_ALTERA_arbitrary_precision_integers %s -o - | FileCheck %s --check-prefixes=CHECK,CHECK-ALTERA
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_INTEL_int4 %s -o - -filetype=obj | spirv-val %}
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_ALTERA_arbitrary_precision_integers %s -o - -filetype=obj | spirv-val %}

; 4-bit integer values that are not packed in a wider integer use a 4-bit
; integer type.

; CHECK-INT4-DAG: OpCapability Int4TypeINTEL
; CHECK-ALTERA-DAG: OpCapability ArbitraryPrecisionIntegersALTERA
; CHECK-DAG: OpCapability Float4EXT
; CHECK-INT4-DAG: OpExtension "SPV_INTEL_int4"
; CHECK-ALTERA-DAG: OpExtension "SPV_ALTERA_arbitrary_precision_integers"
; CHECK-DAG: OpExtension "SPV_EXT_ocp_microscaling_types"

; CHECK-DAG: %[[#I4:]] = OpTypeInt 4 0
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16{{$}}
; CHECK-DAG: %[[#E2M1:]] = OpTypeFloat 4 4225

; CHECK-LABEL: Begin function scalar_to_half{{$}}
; CHECK: %[[#T:]] = OpUConvert %[[#I4]] %[[#]]
; CHECK: %[[#C:]] = OpBitcast %[[#E2M1]] %[[#T]]
; CHECK: OpFConvert %[[#HALF]] %[[#C]]
define spir_func half @scalar_to_half(i8 %x) {
  %t = trunc i8 %x to i4
  %r = call half @llvm.convert.from.arbitrary.fp.f16.i4(i4 %t, metadata !"Float4E2M1FN")
  ret half %r
}

; CHECK-LABEL: Begin function half_to_scalar{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALF]]
; CHECK: %[[#C:]] = OpFConvert %[[#E2M1]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I4]] %[[#C]]
; CHECK: OpUConvert %[[#]] %[[#R]]
define spir_func i8 @half_to_scalar(half %x) {
  %v = call i4 @llvm.convert.to.arbitrary.fp.i4.f16(half %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  %r = zext i4 %v to i8
  ret i8 %r
}

