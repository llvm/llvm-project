; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_KHR_bfloat16 %s -o - | FileCheck %s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_KHR_bfloat16 %s -o - | FileCheck %s --check-prefix=CHECK-ABSENT \
; RUN:   --implicit-check-not="OpTypeInt 4" --implicit-check-not=SPV_EXT_float8 --implicit-check-not=Float8EXT \
; RUN:   --implicit-check-not=FPRoundingMode --implicit-check-not=SaturatedToLargestFloat8NormalConversionEXT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_KHR_bfloat16 %s -o - -filetype=obj | spirv-val %}

; Packed E2M1 values are converted through a single OpBitcast between the
; packing integer and the E2M1 vector, without a 4-bit integer type.

; CHECK-ABSENT: OpCapability Float4EXT

; CHECK: OpCapability Float4EXT
; CHECK: OpExtension "SPV_EXT_ocp_microscaling_types"

; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I8V2:]] = OpTypeVector %[[#I8]] 2
; CHECK-DAG: %[[#I16:]] = OpTypeInt 16 0
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#I64:]] = OpTypeInt 64 0
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16{{$}}
; CHECK-DAG: %[[#HALFV2:]] = OpTypeVector %[[#HALF]] 2
; CHECK-DAG: %[[#HALFV4:]] = OpTypeVector %[[#HALF]] 4
; CHECK-DAG: %[[#HALFV16:]] = OpTypeVector %[[#HALF]] 16
; CHECK-DAG: %[[#BF16:]] = OpTypeFloat 16 0
; CHECK-DAG: %[[#BF16V2:]] = OpTypeVector %[[#BF16]] 2
; CHECK-DAG: %[[#BF16V4:]] = OpTypeVector %[[#BF16]] 4
; CHECK-DAG: %[[#BF16V8:]] = OpTypeVector %[[#BF16]] 8
; CHECK-DAG: %[[#E2M1:]] = OpTypeFloat 4 4225
; CHECK-DAG: %[[#E2M1V2:]] = OpTypeVector %[[#E2M1]] 2
; CHECK-DAG: %[[#E2M1V4:]] = OpTypeVector %[[#E2M1]] 4
; CHECK-DAG: %[[#E2M1V8:]] = OpTypeVector %[[#E2M1]] 8
; CHECK-DAG: %[[#E2M1V16:]] = OpTypeVector %[[#E2M1]] 16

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

; CHECK-LABEL: Begin function i16_to_bf16{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I16]]
; CHECK: %[[#C:]] = OpBitcast %[[#E2M1V4]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#BF16V4]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <4 x bfloat> @i16_to_bf16(i16 %x) {
  %v = bitcast i16 %x to <4 x i4>
  %r = call <4 x bfloat> @llvm.convert.from.arbitrary.fp.v4bf16.v4i4(<4 x i4> %v, metadata !"Float4E2M1FN")
  ret <4 x bfloat> %r
}

; CHECK-LABEL: Begin function bf16_to_i32{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#BF16V8]]
; CHECK: %[[#C:]] = OpFConvert %[[#E2M1V8]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I32]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func i32 @bf16_to_i32(<8 x bfloat> %x) {
  %v = call <8 x i4> @llvm.convert.to.arbitrary.fp.v8i4.v8bf16(<8 x bfloat> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 false)
  %r = bitcast <8 x i4> %v to i32
  ret i32 %r
}

; CHECK-LABEL: Begin function i64_to_half{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#I64]]
; CHECK: %[[#C:]] = OpBitcast %[[#E2M1V16]] %[[#X]]
; CHECK: %[[#R:]] = OpFConvert %[[#HALFV16]] %[[#C]]
; CHECK: OpReturnValue %[[#R]]
define spir_func <16 x half> @i64_to_half(i64 %x) {
  %v = bitcast i64 %x to <16 x i4>
  %r = call <16 x half> @llvm.convert.from.arbitrary.fp.v16f16.v16i4(<16 x i4> %v, metadata !"Float4E2M1FN")
  ret <16 x half> %r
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

; All bitcasts of the result to the same type use the same OpBitcast.
; CHECK-LABEL: Begin function two_bitcasts{{$}}
; CHECK: %[[#X:]] = OpFunctionParameter %[[#HALFV2]]
; CHECK: %[[#C:]] = OpFConvert %[[#E2M1V2]] %[[#X]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8]] %[[#C]]
; CHECK: OpStore %[[#]] %[[#R]]
; CHECK: OpReturnValue %[[#R]]
define spir_func i8 @two_bitcasts(<2 x half> %x, ptr addrspace(1) %p) {
  %v = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  %r = bitcast <2 x i4> %v to i8
  %s = bitcast <2 x i4> %v to i8
  store i8 %s, ptr addrspace(1) %p
  ret i8 %r
}

; An unused conversion is dropped.
; CHECK-LABEL: Begin function unused{{$}}
; CHECK-NOT: OpFConvert
; CHECK: OpFunctionEnd
define spir_func void @unused(<2 x half> %x) {
  %v = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  ret void
}
