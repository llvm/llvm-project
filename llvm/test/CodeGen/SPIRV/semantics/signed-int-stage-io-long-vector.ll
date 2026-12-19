; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-vertex -spirv-ext=+SPV_EXT_long_vector %s -o - | FileCheck %s

; Signed vectors of more than 4 elements use OpTypeVectorIdEXT. Not validated:
; Vulkan forbids long vectors in Input and Output
; (VUID-StandaloneSpirv-Type-12297).

; CHECK-DAG: OpName %[[#IN:]] "in"
; CHECK-DAG: OpName %[[#OUT:]] "out"
; CHECK-DAG: %[[#U32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#S32:]] = OpTypeInt 32 1
; CHECK-DAG: %[[#C5:]] = OpConstant %[[#U32]] 5
; CHECK-DAG: %[[#UV5:]] = OpTypeVectorIdEXT %[[#U32]] %[[#C5]]
; CHECK-DAG: %[[#SV5:]] = OpTypeVectorIdEXT %[[#S32]] %[[#C5]]

; CHECK: %[[#L:]] = OpLoad %[[#SV5]] %[[#IN]]
; CHECK-NEXT: %[[#LU:]] = OpBitcast %[[#UV5]] %[[#L]]
; CHECK-NEXT: %[[#LS:]] = OpBitcast %[[#SV5]] %[[#LU]]
; CHECK-NEXT: OpStore %[[#OUT]] %[[#LS]]

@in = external hidden thread_local addrspace(7) externally_initialized constant <5 x i32>, !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}
@out = external hidden thread_local addrspace(8) global <5 x i32>, !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}

define void @main() #0 {
entry:
  %v = load <5 x i32>, ptr addrspace(7) @in, align 32
  store <5 x i32> %v, ptr addrspace(8) @out, align 32
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }
