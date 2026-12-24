; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_KHR_bfloat16 %s -o - | FileCheck %s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_KHR_bfloat16 %s -o - | FileCheck %s --check-prefix=CHECK-ABSENT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_KHR_bfloat16 %s -o - -filetype=obj | spirv-val %}

; Packed E2M1 values are converted through a single OpBitcast between the
; packing integer and the E2M1 vector, without a 4-bit integer type.

; CHECK-ABSENT-NOT: OpTypeInt 4
; CHECK-ABSENT-NOT: SPV_EXT_float8
; CHECK-ABSENT-NOT: Float8EXT
; CHECK-ABSENT-NOT: FPRoundingMode
; CHECK-ABSENT-NOT: SaturatedToLargestFloat8NormalConversionEXT

; CHECK: OpCapability Float4EXT
; CHECK: OpExtension "SPV_EXT_ocp_microscaling_types"

; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I8V2:]] = OpTypeVector %[[#I8]] 2
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16{{$}}
; CHECK-DAG: %[[#HALFV2:]] = OpTypeVector %[[#HALF]] 2
; CHECK-DAG: %[[#HALFV4:]] = OpTypeVector %[[#HALF]] 4
; CHECK-DAG: %[[#BF16:]] = OpTypeFloat 16 0
; CHECK-DAG: %[[#BF16V2:]] = OpTypeVector %[[#BF16]] 2
; CHECK-DAG: %[[#E2M1:]] = OpTypeFloat 4 4225
; CHECK-DAG: %[[#E2M1V2:]] = OpTypeVector %[[#E2M1]] 2
; CHECK-DAG: %[[#E2M1V4:]] = OpTypeVector %[[#E2M1]] 4

; CHECK-LABEL: Begin function i8_to_half{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8]]
; CHECK: %[[#C:]] = OpBitcast %[[#E2M1V2]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#HALFV2]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <2 x half> @i8_to_half(i8 %x) {
  %v = bitcast i8 %x to <2 x i4>
  %r = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  ret <2 x half> %r
}

; CHECK-LABEL: Begin function half_to_i8{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALFV2]]
; CHECK: %[[#C:]] = OpFConvert %[[#E2M1V2]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func i8 @half_to_i8(<2 x half> %x) {
  %v = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  %r = bitcast <2 x i4> %v to i8
  ret i8 %r
}

; CHECK-LABEL: Begin function half_to_v2i8{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALFV4]]
; CHECK: %[[#C:]] = OpFConvert %[[#E2M1V4]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8V2]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <2 x i8> @half_to_v2i8(<4 x half> %x) {
  %v = call <4 x i4> @llvm.convert.to.arbitrary.fp.v4i4.v4f16(<4 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  %r = bitcast <4 x i4> %v to <2 x i8>
  ret <2 x i8> %r
}

; A bitcast used by two conversions is converted once per use.
; CHECK-LABEL: Begin function shared_bitcast{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I8]]
; CHECK: %[[#C1:]] = OpBitcast %[[#E2M1V2]] %[[#X]]
; CHECK: OpFConvert %[[#HALFV2]] %[[#C1]]
; CHECK: %[[#C2:]] = OpBitcast %[[#E2M1V2]] %[[#X]]
; CHECK: OpFConvert %[[#BF16V2]] %[[#C2]]
define spir_func <2 x half> @shared_bitcast(i8 %x, ptr addrspace(1) %p) {
  %v = bitcast i8 %x to <2 x i4>
  %a = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  %b = call <2 x bfloat> @llvm.convert.from.arbitrary.fp.v2bf16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  store <2 x bfloat> %b, ptr addrspace(1) %p
  ret <2 x half> %a
}

; A result converted back and stored uses the same packing integer.
; CHECK-LABEL: Begin function quantize{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALFV2]]
; CHECK: %[[#C:]] = OpFConvert %[[#E2M1V2]] %[[#X]]
; CHECK: %[[#P:]] = OpBitcast %[[#I8]] %[[#C]]
; CHECK: OpStore %[[#]] %[[#P]]
; CHECK: %[[#U:]] = OpBitcast %[[#E2M1V2]] %[[#P]]
; CHECK: %[[#R:]] = OpFConvert %[[#HALFV2]] %[[#U]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <2 x half> @quantize(<2 x half> %x, ptr addrspace(1) %p) {
  %t = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  store <2 x i4> %t, ptr addrspace(1) %p
  %r = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %t, metadata !"Float4E2M1FN")
  ret <2 x half> %r
}

; An unused conversion is dropped.
; CHECK-LABEL: Begin function unused{{$}}
; CHECK-NOT: OpFConvert
; CHECK: OpFunctionEnd
define spir_func void @unused(<2 x half> %x) {
  %v = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  ret void
}
