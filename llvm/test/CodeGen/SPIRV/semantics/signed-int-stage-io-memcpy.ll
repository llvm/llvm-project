; RUN: llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; OpCopyMemory requires identical types, so a memcpy between a signed interface
; variable and unsigned memory copies through a value instead. Between two
; signed variables it stays an OpCopyMemory. memmove and memcpy.inline take the
; same path.

; CHECK-DAG: OpName %[[#IN_A:]] "in_a"
; CHECK-DAG: OpName %[[#IN_S:]] "in_s"
; CHECK-DAG: OpName %[[#IN_N:]] "in_n"
; CHECK-DAG: OpName %[[#OUT_A:]] "out_a"
; CHECK-DAG: OpName %[[#OUT_V:]] "out_v"
; CHECK-DAG: OpName %[[#OUT_AV:]] "out_av"
; CHECK-DAG: OpDecorate %[[#U32A2_SB:]] ArrayStride 4
; CHECK-DAG: %[[#U16:]] = OpTypeInt 16 0
; CHECK-DAG: %[[#S16:]] = OpTypeInt 16 1
; CHECK-DAG: %[[#U32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#S32:]] = OpTypeInt 32 1
; CHECK-DAG: %[[#U64:]] = OpTypeInt 64 0
; CHECK-DAG: %[[#S64:]] = OpTypeInt 64 1
; CHECK-DAG: %[[#U32V2:]] = OpTypeVector %[[#U32]] 2
; CHECK-DAG: %[[#S32V2:]] = OpTypeVector %[[#S32]] 2
; CHECK-DAG: %[[#U64V2:]] = OpTypeVector %[[#U64]] 2
; CHECK-DAG: %[[#S64V2:]] = OpTypeVector %[[#S64]] 2
; CHECK-DAG: %[[#U32A2_SB]] = OpTypeArray %[[#U32]] %[[#]]
; CHECK-DAG: %[[#U32A2:]] = OpTypeArray %[[#U32]] %[[#]]
; CHECK-DAG: %[[#S32A2:]] = OpTypeArray %[[#S32]] %[[#]]
; CHECK-DAG: %[[#U16A2:]] = OpTypeArray %[[#U16]] %[[#]]
; CHECK-DAG: %[[#S16A2:]] = OpTypeArray %[[#S16]] %[[#]]
; CHECK-DAG: %[[#U16A2A2:]] = OpTypeArray %[[#U16A2]] %[[#]]
; CHECK-DAG: %[[#S16A2A2:]] = OpTypeArray %[[#S16A2]] %[[#]]
; CHECK-DAG: %[[#U64V2A2:]] = OpTypeArray %[[#U64V2]] %[[#]]
; CHECK-DAG: %[[#S64V2A2:]] = OpTypeArray %[[#S64V2]] %[[#]]

; CHECK: %[[#TMP:]] = OpVariable %[[#]] Function
; CHECK: %[[#A:]] = OpLoad %[[#S32A2]] %[[#IN_A]]
; CHECK: %[[#AU:]] = OpCompositeConstruct %[[#U32A2]]
; CHECK-NEXT: OpStore %[[#TMP]] %[[#AU]]
; CHECK: %[[#B:]] = OpLoad %[[#U32A2]] %[[#TMP]]
; CHECK: %[[#BS:]] = OpCompositeConstruct %[[#S32A2]]
; CHECK-NEXT: OpStore %[[#OUT_A]] %[[#BS]]
; CHECK-NEXT: OpCopyMemory %[[#OUT_A]] %[[#IN_A]]

; CHECK-NEXT: %[[#S:]] = OpLoad %[[#S32]] %[[#IN_S]]
; CHECK-NEXT: %[[#SU:]] = OpBitcast %[[#U32]] %[[#S]]
; CHECK-NEXT: OpStore %[[#]] %[[#SU]]
; CHECK-NEXT: %[[#V:]] = OpLoad %[[#U32V2]]
; CHECK-NEXT: %[[#VS:]] = OpBitcast %[[#S32V2]] %[[#V]]
; CHECK-NEXT: OpStore %[[#OUT_V]] %[[#VS]]
; CHECK-NEXT: OpLoad %[[#S16A2A2]] %[[#IN_N]]
; CHECK: %[[#NU:]] = OpCompositeConstruct %[[#U16A2A2]]
; CHECK-NEXT: OpStore %[[#]] %[[#NU]]

; A memcpy from a GEP of a signed variable.
; CHECK-NEXT: %[[#ROW:]] = OpInBoundsAccessChain %[[#]] %[[#IN_N]]
; CHECK-NEXT: OpLoad %[[#S16A2]] %[[#ROW]]
; CHECK: %[[#RU:]] = OpCompositeConstruct %[[#U16A2]]
; CHECK-NEXT: OpStore %[[#]] %[[#RU]]

; CHECK-NEXT: OpLoad %[[#U64V2A2]]
; CHECK-NEXT: OpCompositeExtract %[[#U64V2]]
; CHECK-NEXT: OpBitcast %[[#S64V2]]
; CHECK: %[[#AVS:]] = OpCompositeConstruct %[[#S64V2A2]]
; CHECK-NEXT: OpStore %[[#OUT_AV]] %[[#AVS]]

; Element-wise conversion also copies between layouts, which OpCopyMemory
; cannot.
; CHECK: %[[#SB:]] = OpLoad %[[#U32A2_SB]]
; CHECK: %[[#SBS:]] = OpCompositeConstruct %[[#S32A2]]
; CHECK-NEXT: OpStore %[[#OUT_A]] %[[#SBS]]

; A volatile memcpy keeps Volatile on both accesses.
; CHECK: OpLoad %[[#S32A2]] %[[#IN_A]] Volatile
; CHECK: OpStore %[[#TMP]] %[[#]] Volatile

@in_a = external hidden thread_local addrspace(7) externally_initialized constant [2 x i32], !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}
@in_s = external hidden thread_local addrspace(7) externally_initialized constant i32, !spirv.Decorations !{!{i32 30, i32 2}}, !spirv.signed !{}
@in_n = external hidden thread_local addrspace(7) externally_initialized constant [2 x [2 x i16]], !spirv.Decorations !{!{i32 30, i32 3}}, !spirv.signed !{}
@out_a = external hidden thread_local addrspace(8) global [2 x i32], !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}
@out_v = external hidden thread_local addrspace(8) global <2 x i32>, !spirv.Decorations !{!{i32 30, i32 2}}, !spirv.signed !{}
@out_av = external hidden thread_local addrspace(8) global [2 x <2 x i64>], !spirv.Decorations !{!{i32 30, i32 3}}, !spirv.signed !{}
@.str = private unnamed_addr constant [4 x i8] c"Buf\00", align 1

define void @main() #0 {
entry:
  %tmp = alloca [2 x i32], align 4
  %ts = alloca i32, align 4
  %tv = alloca <2 x i32>, align 8
  %tn = alloca [2 x [2 x i16]], align 2
  %tr = alloca [2 x i16], align 2
  %tav = alloca [2 x <2 x i64>], align 16
  call void @llvm.memcpy.p0.p7.i32(ptr align 4 %tmp, ptr addrspace(7) align 4 @in_a, i32 8, i1 false)
  call void @llvm.memcpy.p8.p0.i32(ptr addrspace(8) align 4 @out_a, ptr align 4 %tmp, i32 8, i1 false)
  call void @llvm.memcpy.p8.p7.i32(ptr addrspace(8) align 4 @out_a, ptr addrspace(7) align 4 @in_a, i32 8, i1 false)
  call void @llvm.memcpy.p0.p7.i32(ptr align 4 %ts, ptr addrspace(7) align 4 @in_s, i32 4, i1 false)
  call void @llvm.memmove.p8.p0.i32(ptr addrspace(8) align 8 @out_v, ptr align 8 %tv, i32 8, i1 false)
  call void @llvm.memcpy.inline.p0.p7.i32(ptr align 2 %tn, ptr addrspace(7) align 2 @in_n, i32 8, i1 false)
  %row = getelementptr inbounds nuw [2 x [2 x i16]], ptr addrspace(7) @in_n, i32 0, i32 1
  call void @llvm.memcpy.p0.p7.i32(ptr align 2 %tr, ptr addrspace(7) align 2 %row, i32 4, i1 false)
  call void @llvm.memcpy.p8.p0.i32(ptr addrspace(8) align 16 @out_av, ptr align 16 %tav, i32 32, i1 false)
  %h = call target("spirv.VulkanBuffer", [0 x [2 x i32]], 12, 0) @llvm.spv.resource.handlefrombinding(i32 0, i32 0, i32 1, i32 0, ptr @.str)
  %sb = call ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x [2 x i32]], 12, 0) %h, i32 0)
  call void @llvm.memcpy.p8.p11.i32(ptr addrspace(8) align 4 @out_a, ptr addrspace(11) align 4 %sb, i32 8, i1 false)
  call void @llvm.memcpy.p0.p7.i32(ptr align 4 %tmp, ptr addrspace(7) align 4 @in_a, i32 8, i1 true)
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }
