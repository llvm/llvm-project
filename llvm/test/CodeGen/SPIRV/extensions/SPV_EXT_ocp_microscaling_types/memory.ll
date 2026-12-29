; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_KHR_bfloat16,+SPV_EXT_long_vector %s -o - | FileCheck %s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_KHR_bfloat16,+SPV_EXT_long_vector %s -o - | FileCheck %s --check-prefix=CHECK-ABSENT
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_ocp_microscaling_types,+SPV_KHR_bfloat16,+SPV_EXT_long_vector %s -o - -filetype=obj | spirv-val %}

; Optimized IR loads, stores and materializes packed E2M1 values as 4-bit
; integer vectors. These are accessed through the packing integer instead.

; CHECK-ABSENT-NOT: OpTypeInt 4

; CHECK-DAG: %[[#I8:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#I8V16:]] = OpTypeVector %[[#I8]] 16
; CHECK-DAG: %[[#I16:]] = OpTypeInt 16 0
; CHECK-DAG: %[[#HALF:]] = OpTypeFloat 16{{$}}
; CHECK-DAG: %[[#HALFV2:]] = OpTypeVector %[[#HALF]] 2
; CHECK-DAG: %[[#HALFV4:]] = OpTypeVector %[[#HALF]] 4
; CHECK-DAG: %[[#BF16:]] = OpTypeFloat 16 0
; CHECK-DAG: %[[#BF16V2:]] = OpTypeVector %[[#BF16]] 2
; CHECK-DAG: %[[#E2M1:]] = OpTypeFloat 4 4225
; CHECK-DAG: %[[#E2M1V2:]] = OpTypeVector %[[#E2M1]] 2
; CHECK-DAG: %[[#E2M1V4:]] = OpTypeVector %[[#E2M1]] 4
; CHECK-DAG: %[[#E2M1V32:]] = OpTypeVectorIdEXT %[[#E2M1]] %[[#]]
; CHECK-DAG: %[[#C37:]] = OpConstant %[[#I8]] 37

; CHECK-LABEL: Begin function load_convert_store{{$}}
; CHECK: %[[#L:]] = OpLoad %[[#I8]] %[[#]] Aligned|Nontemporal 1
; CHECK: %[[#A:]] = OpBitcast %[[#E2M1V2]] %[[#L]]
; CHECK: %[[#H:]] = OpFConvert %[[#HALFV2]] %[[#A]]
; CHECK: %[[#B:]] = OpFConvert %[[#E2M1V2]] %[[#H]]
; CHECK: %[[#R:]] = OpBitcast %[[#I8]] %[[#B]]
; CHECK: OpStore %[[#]] %[[#R]] Aligned 1
define spir_kernel void @load_convert_store(ptr addrspace(1) %in, ptr addrspace(1) %out) {
  %v = load <2 x i4>, ptr addrspace(1) %in, align 1, !nontemporal !0
  %h = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  %t = call <2 x i4> @llvm.convert.to.arbitrary.fp.v2i4.v2f16(<2 x half> %h, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  store <2 x i4> %t, ptr addrspace(1) %out, align 1
  ret void
}

; Element 0 is held in the low bits: <i4 5, i4 2> is 0x25.
; CHECK-LABEL: Begin function constant{{$}}
; CHECK: %[[#A:]] = OpBitcast %[[#E2M1V2]] %[[#C37]]
; CHECK: OpFConvert %[[#HALFV2]] %[[#A]]
define spir_func <2 x half> @constant() {
  %r = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> <i4 5, i4 2>, metadata !"Float4E2M1FN")
  ret <2 x half> %r
}

; CHECK-LABEL: Begin function shared_load{{$}}
; CHECK: %[[#L:]] = OpLoad %[[#I8]]
; CHECK: %[[#A:]] = OpBitcast %[[#E2M1V2]] %[[#L]]
; CHECK: OpFConvert %[[#HALFV2]] %[[#A]]
; CHECK: %[[#B:]] = OpBitcast %[[#E2M1V2]] %[[#L]]
; CHECK: OpFConvert %[[#BF16V2]] %[[#B]]
define spir_func <2 x half> @shared_load(ptr addrspace(1) %p, ptr addrspace(1) %q) {
  %v = load <2 x i4>, ptr addrspace(1) %p, align 1
  %a = call <2 x half> @llvm.convert.from.arbitrary.fp.v2f16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  %b = call <2 x bfloat> @llvm.convert.from.arbitrary.fp.v2bf16.v2i4(<2 x i4> %v, metadata !"Float4E2M1FN")
  store <2 x bfloat> %b, ptr addrspace(1) %q, align 4
  ret <2 x half> %a
}

; A stored result and a bitcast of it use the same packing integer.
; CHECK-LABEL: Begin function store_and_bitcast{{$}}
; CHECK: %[[#C:]] = OpFConvert %[[#E2M1V4]] %[[#]]
; CHECK: %[[#R:]] = OpBitcast %[[#I16]] %[[#C]]
; CHECK: OpStore %[[#]] %[[#R]] Aligned 2
; CHECK: OpStore %[[#]] %[[#R]] Aligned 2
define spir_func void @store_and_bitcast(<4 x half> %x, ptr addrspace(1) %p, ptr addrspace(1) %q) {
  %v = call <4 x i4> @llvm.convert.to.arbitrary.fp.v4i4.v4f16(<4 x half> %x, metadata !"Float4E2M1FN", metadata !"round.tonearest", i1 true)
  store <4 x i4> %v, ptr addrspace(1) %p, align 2
  %c = bitcast <4 x i4> %v to i16
  store i16 %c, ptr addrspace(1) %q, align 2
  ret void
}

; Values wider than 64 bits are packed in a vector of i8.
; CHECK-LABEL: Begin function wide{{$}}
; CHECK: %[[#L:]] = OpLoad %[[#I8V16]]
; CHECK: OpBitcast %[[#E2M1V32]] %[[#L]]
define spir_func void @wide(ptr addrspace(1) %p, ptr addrspace(1) %q) {
  %v = load <32 x i4>, ptr addrspace(1) %p, align 16
  %r = call <32 x half> @llvm.convert.from.arbitrary.fp.v32f16.v32i4(<32 x i4> %v, metadata !"Float4E2M1FN")
  store <32 x half> %r, ptr addrspace(1) %q, align 64
  ret void
}

!0 = !{i32 1}
