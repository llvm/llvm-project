; RUN: llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; OpCopyMemory requires identical types, so a memcpy between a signed interface
; variable and unsigned memory copies through a value instead. Between two
; signed variables it stays an OpCopyMemory.

; CHECK-DAG: OpName %[[#IN_A:]] "in_a"
; CHECK-DAG: OpName %[[#OUT_A:]] "out_a"
; CHECK-DAG: %[[#U32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#S32:]] = OpTypeInt 32 1
; CHECK-DAG: %[[#U32A2:]] = OpTypeArray %[[#U32]] %[[#]]
; CHECK-DAG: %[[#S32A2:]] = OpTypeArray %[[#S32]] %[[#]]

; CHECK: %[[#TMP:]] = OpVariable %[[#]] Function
; CHECK: %[[#A:]] = OpLoad %[[#S32A2]] %[[#IN_A]]
; CHECK: %[[#AU:]] = OpCompositeConstruct %[[#U32A2]]
; CHECK-NEXT: OpStore %[[#TMP]] %[[#AU]]
; CHECK: %[[#B:]] = OpLoad %[[#U32A2]] %[[#TMP]]
; CHECK: %[[#BS:]] = OpCompositeConstruct %[[#S32A2]]
; CHECK-NEXT: OpStore %[[#OUT_A]] %[[#BS]]
; CHECK-NEXT: OpCopyMemory %[[#OUT_A]] %[[#IN_A]]

@in_a = external hidden thread_local addrspace(7) externally_initialized constant [2 x i32], !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}
@out_a = external hidden thread_local addrspace(8) global [2 x i32], !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}

define void @main() #0 {
entry:
  %tmp = alloca [2 x i32], align 4
  call void @llvm.memcpy.p0.p7.i32(ptr align 4 %tmp, ptr addrspace(7) align 4 @in_a, i32 8, i1 false)
  call void @llvm.memcpy.p8.p0.i32(ptr addrspace(8) align 4 @out_a, ptr align 4 %tmp, i32 8, i1 false)
  call void @llvm.memcpy.p8.p7.i32(ptr addrspace(8) align 4 @out_a, ptr addrspace(7) align 4 @in_a, i32 8, i1 false)
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }
