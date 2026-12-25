; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_bit_instructions %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_bit_instructions %s -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_int4 %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_INTEL_int4 %s -o - -filetype=obj | spirv-val %}
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_ALTERA_arbitrary_precision_integers %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_ALTERA_arbitrary_precision_integers %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: %[[#i32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#i16:]] = OpTypeInt 16 0
; CHECK-DAG: %[[#v16i16:]] = OpTypeVector %[[#i16]] 16
; CHECK-DAG: %[[#v8i16:]] = OpTypeVector %[[#i16]] 8
; CHECK-DAG: %[[#v16i32:]] = OpTypeVector %[[#i32]] 16
; CHECK-DAG: %[[#v3i32:]] = OpTypeVector %[[#i32]] 3

; CHECK: %[[#]] = OpFunction
; CHECK-COUNT-5: %[[#]] = OpBitCount %[[#i32]]
; CHECK-NOT: OpBitCount
; CHECK: OpFunctionEnd

define spir_kernel void @test_v5i32(ptr addrspace(1) %p) {
  %x = load <5 x i32>, ptr addrspace(1) %p
  %count = call <5 x i32> @llvm.ctpop.v5i32(<5 x i32> %x)
  store <5 x i32> %count, ptr addrspace(1) %p
  ret void
}

; CHECK: %[[#]] = OpFunction
; CHECK: %[[#]] = OpBitCount %[[#v16i16]]
; CHECK: %[[#]] = OpBitCount %[[#v8i16]]
; CHECK: OpFunctionEnd

define spir_kernel void @test_v24i16(ptr addrspace(1) %p) {
  %x = load <24 x i16>, ptr addrspace(1) %p
  %count = call <24 x i16> @llvm.ctpop.v24i16(<24 x i16> %x)
  store <24 x i16> %count, ptr addrspace(1) %p
  ret void
}

; A 3-element vector is valid and must not be scalarized.
; CHECK: %[[#]] = OpFunction
; CHECK: %[[#]] = OpBitCount
; CHECK-NOT: OpBitCount
; CHECK: OpFunctionEnd

define spir_kernel void @test_v3i24(ptr addrspace(1) %p) {
  %x = load <3 x i24>, ptr addrspace(1) %p
  %count = call <3 x i24> @llvm.ctpop.v3i24(<3 x i24> %x)
  store <3 x i24> %count, ptr addrspace(1) %p
  ret void
}

; CHECK: %[[#]] = OpFunction
; CHECK: %[[#]] = OpBitCount %[[#v16i32]] %[[#]]
; CHECK: %[[#]] = OpBitCount %[[#i32]] %[[#]]
; CHECK-NOT: OpBitCount
; CHECK: OpFunctionEnd

define spir_kernel void @test_v17i32(ptr addrspace(1) %p) {
  %x = load <17 x i32>, ptr addrspace(1) %p
  %count = call <17 x i32> @llvm.ctpop.v17i32(<17 x i32> %x)
  store <17 x i32> %count, ptr addrspace(1) %p
  ret void
}

; CHECK: %[[#]] = OpFunction
; CHECK: %[[#]] = OpBitCount %[[#v16i32]] %[[#]]
; CHECK: %[[#]] = OpBitCount %[[#v3i32]] %[[#]]
; CHECK-NOT: OpBitCount
; CHECK: OpFunctionEnd

define spir_kernel void @test_v19i32(ptr addrspace(1) %p) {
  %x = load <19 x i32>, ptr addrspace(1) %p
  %count = call <19 x i32> @llvm.ctpop.v19i32(<19 x i32> %x)
  store <19 x i32> %count, ptr addrspace(1) %p
  ret void
}

; CHECK: %[[#]] = OpFunction
; CHECK: %[[#]] = OpBitCount %[[#v16i32]] %[[#]]
; CHECK-COUNT-5: %[[#]] = OpBitCount %[[#i32]] %[[#]]
; CHECK-NOT: OpBitCount
; CHECK: OpFunctionEnd

define spir_kernel void @test_v21i32(ptr addrspace(1) %p) {
  %x = load <21 x i32>, ptr addrspace(1) %p
  %count = call <21 x i32> @llvm.ctpop.v21i32(<21 x i32> %x)
  store <21 x i32> %count, ptr addrspace(1) %p
  ret void
}

; CHECK: %[[#]] = OpFunction
; CHECK-COUNT-2: %[[#]] = OpBitCount %[[#v16i16]] %[[#]]
; CHECK: %[[#]] = OpBitCount %[[#v8i16]] %[[#]]
; CHECK-NOT: OpBitCount
; CHECK: OpFunctionEnd

define spir_kernel void @test_v40i16(ptr addrspace(1) %p) {
  %x = load <40 x i16>, ptr addrspace(1) %p
  %count = call <40 x i16> @llvm.ctpop.v40i16(<40 x i16> %x)
  store <40 x i16> %count, ptr addrspace(1) %p
  ret void
}
