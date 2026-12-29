; RUN: llc -O0 -mtriple=spirv32-unknown-unknown %s -o - | FileCheck %s --check-prefix=CHECK
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv32-unknown-unknown %s -o - -filetype=obj | spirv-val %}

target datalayout = "e-p:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv32-unknown-unknown"

; CHECK: OpDecorate %[[#NumWorkgroups:]] BuiltIn NumWorkgroups
; CHECK: OpDecorate %[[#WorkgroupSize:]] BuiltIn WorkgroupSize
; CHECK: OpDecorate %[[#WorkgroupId:]] BuiltIn WorkgroupId
; CHECK: OpDecorate %[[#LocalInvocationId:]] BuiltIn LocalInvocationId
; CHECK: OpDecorate %[[#GlobalInvocationId:]] BuiltIn GlobalInvocationId
; CHECK: OpDecorate %[[#GlobalSize:]] BuiltIn GlobalSize
; CHECK: OpDecorate %[[#GlobalOffset:]] BuiltIn GlobalOffset
; CHECK: OpDecorate %[[#SubgroupSize:]] BuiltIn SubgroupSize
; CHECK: OpDecorate %[[#SubgroupMaxSize:]] BuiltIn SubgroupMaxSize
; CHECK: OpDecorate %[[#NumSubgroups:]] BuiltIn NumSubgroups
; CHECK: OpDecorate %[[#SubgroupId:]] BuiltIn SubgroupId
; CHECK: OpDecorate %[[#SubgroupLocalInvocationId:]] BuiltIn SubgroupLocalInvocationId
; CHECK: %[[#I32:]] = OpTypeInt 32 0
; CHECK: %[[#I32PTR:]] = OpTypePointer Input %[[#I32]]
; CHECK: %[[#I32V3:]] = OpTypeVector %[[#I32]] 3
; CHECK: %[[#I32V3PTR:]] = OpTypePointer Input %[[#I32V3]]
; CHECK: %[[#NumWorkgroups]] = OpVariable %[[#I32V3PTR]] Input
; CHECK: %[[#WorkgroupSize]] = OpVariable %[[#I32V3PTR]] Input
; CHECK: %[[#WorkgroupId]] = OpVariable %[[#I32V3PTR]] Input
; CHECK: %[[#LocalInvocationId]] = OpVariable %[[#I32V3PTR]] Input
; CHECK: %[[#GlobalInvocationId]] = OpVariable %[[#I32V3PTR]] Input
; CHECK: %[[#GlobalSize]] = OpVariable %[[#I32V3PTR]] Input
; CHECK: %[[#GlobalOffset]] = OpVariable %[[#I32V3PTR]] Input
; CHECK: %[[#SubgroupSize]] = OpVariable %[[#I32PTR]] Input
; CHECK: %[[#SubgroupMaxSize]] = OpVariable %[[#I32PTR]] Input
; CHECK: %[[#NumSubgroups]] = OpVariable %[[#I32PTR]] Input
; CHECK: %[[#SubgroupId]] = OpVariable %[[#I32PTR]] Input
; CHECK: %[[#SubgroupLocalInvocationId]] = OpVariable %[[#I32PTR]] Input

@G_spv_num_workgroups_0 = global i32 0
@G_spv_num_workgroups_1 = global i32 0
@G_spv_num_workgroups_2 = global i32 0
@G_spv_workgroup_size_0 = global i32 0
@G_spv_workgroup_size_1 = global i32 0
@G_spv_workgroup_size_2 = global i32 0
@G_spv_group_id_0 = global i32 0
@G_spv_group_id_1 = global i32 0
@G_spv_group_id_2 = global i32 0
@G_spv_thread_id_in_group_0 = global i32 0
@G_spv_thread_id_in_group_1 = global i32 0
@G_spv_thread_id_in_group_2 = global i32 0
@G_spv_thread_id_0 = global i32 0
@G_spv_thread_id_1 = global i32 0
@G_spv_thread_id_2 = global i32 0
@G_spv_global_size_0 = global i32 0
@G_spv_global_size_1 = global i32 0
@G_spv_global_size_2 = global i32 0
@G_spv_global_offset_0 = global i32 0
@G_spv_global_offset_1 = global i32 0
@G_spv_global_offset_2 = global i32 0

; Function Attrs: convergent noinline norecurse nounwind optnone
define spir_func void @test_id_and_range() {
entry:
  %ssize = alloca i32, align 4
  %smax = alloca i32, align 4
  %snum = alloca i32, align 4
  %sid = alloca i32, align 4
  %sinvocid = alloca i32, align 4
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#NumWorkgroups]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 0
  %spv.num.workgroups = call i32 @llvm.spv.num.workgroups.i32(i32 0)
  store i32 %spv.num.workgroups, ptr @G_spv_num_workgroups_0
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#NumWorkgroups]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 1
  %spv.num.workgroups1 = call i32 @llvm.spv.num.workgroups.i32(i32 1)
  store i32 %spv.num.workgroups1, ptr @G_spv_num_workgroups_1
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#NumWorkgroups]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 2
  %spv.num.workgroups2 = call i32 @llvm.spv.num.workgroups.i32(i32 2)
  store i32 %spv.num.workgroups2, ptr @G_spv_num_workgroups_2
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#WorkgroupSize]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 0
  %spv.workgroup.size = call i32 @llvm.spv.workgroup.size.i32(i32 0)
  store i32 %spv.workgroup.size, ptr @G_spv_workgroup_size_0
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#WorkgroupSize]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 1
  %spv.workgroup.size3 = call i32 @llvm.spv.workgroup.size.i32(i32 1)
  store i32 %spv.workgroup.size3, ptr @G_spv_workgroup_size_1
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#WorkgroupSize]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 2
  %spv.workgroup.size4 = call i32 @llvm.spv.workgroup.size.i32(i32 2)
  store i32 %spv.workgroup.size4, ptr @G_spv_workgroup_size_2
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#WorkgroupId]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 0
  %spv.group.id = call i32 @llvm.spv.group.id.i32(i32 0)
  store i32 %spv.group.id, ptr @G_spv_group_id_0
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#WorkgroupId]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 1
  %spv.group.id5 = call i32 @llvm.spv.group.id.i32(i32 1)
  store i32 %spv.group.id5, ptr @G_spv_group_id_1
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#WorkgroupId]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 2
  %spv.group.id6 = call i32 @llvm.spv.group.id.i32(i32 2)
  store i32 %spv.group.id6, ptr @G_spv_group_id_2
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#LocalInvocationId]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 0
  %spv.thread.id.in.group = call i32 @llvm.spv.thread.id.in.group.i32(i32 0)
  store i32 %spv.thread.id.in.group, ptr @G_spv_thread_id_in_group_0
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#LocalInvocationId]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 1
  %spv.thread.id.in.group7 = call i32 @llvm.spv.thread.id.in.group.i32(i32 1)
  store i32 %spv.thread.id.in.group7, ptr @G_spv_thread_id_in_group_1
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#LocalInvocationId]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 2
  %spv.thread.id.in.group8 = call i32 @llvm.spv.thread.id.in.group.i32(i32 2)
  store i32 %spv.thread.id.in.group8, ptr @G_spv_thread_id_in_group_2
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#GlobalInvocationId]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 0
  %spv.thread.id = call i32 @llvm.spv.thread.id.i32(i32 0)
  store i32 %spv.thread.id, ptr @G_spv_thread_id_0
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#GlobalInvocationId]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 1
  %spv.thread.id9 = call i32 @llvm.spv.thread.id.i32(i32 1)
  store i32 %spv.thread.id9, ptr @G_spv_thread_id_1
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#GlobalInvocationId]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 2
  %spv.thread.id10 = call i32 @llvm.spv.thread.id.i32(i32 2)
  store i32 %spv.thread.id10, ptr @G_spv_thread_id_2
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#GlobalSize]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 0
  %spv.num.workgroups11 = call i32 @llvm.spv.global.size.i32(i32 0)
  store i32 %spv.num.workgroups11, ptr @G_spv_global_size_0
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#GlobalSize]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 1
  %spv.num.workgroups12 = call i32 @llvm.spv.global.size.i32(i32 1)
  store i32 %spv.num.workgroups12, ptr @G_spv_global_size_1
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#GlobalSize]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 2
  %spv.num.workgroups13 = call i32 @llvm.spv.global.size.i32(i32 2)
  store i32 %spv.num.workgroups13, ptr @G_spv_global_size_2
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#GlobalOffset]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 0
  %spv.global.offset = call i32 @llvm.spv.global.offset.i32(i32 0)
  store i32 %spv.global.offset, ptr @G_spv_global_offset_0
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#GlobalOffset]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 1
  %spv.global.offset14 = call i32 @llvm.spv.global.offset.i32(i32 1)
  store i32 %spv.global.offset14, ptr @G_spv_global_offset_1
; CHECK: %[[#LD:]] = OpLoad %[[#I32V3]] %[[#GlobalOffset]]
; CHECK: OpCompositeExtract %[[#I32]] %[[#LD]] 2
  %spv.global.offset15 = call i32 @llvm.spv.global.offset.i32(i32 2)
  store i32 %spv.global.offset15, ptr @G_spv_global_offset_2
; CHECK: OpLoad %[[#I32]] %[[#SubgroupSize]]
  %0 = call i32 @llvm.spv.subgroup.size()
  store i32 %0, ptr %ssize, align 4
; CHECK: OpLoad %[[#I32]] %[[#SubgroupMaxSize]]
  %1 = call i32 @llvm.spv.subgroup.max.size()
  store i32 %1, ptr %smax, align 4
; CHECK: OpLoad %[[#I32]] %[[#NumSubgroups]]
  %2 = call i32 @llvm.spv.num.subgroups()
  store i32 %2, ptr %snum, align 4
; CHECK: OpLoad %[[#I32]] %[[#SubgroupId]]
  %3 = call i32 @llvm.spv.subgroup.id()
  store i32 %3, ptr %sid, align 4
; CHECK: OpLoad %[[#I32]] %[[#SubgroupLocalInvocationId]]
  %4 = call i32 @llvm.spv.subgroup.local.invocation.id()
  store i32 %4, ptr %sinvocid, align 4
  ret void
}

declare i32 @llvm.spv.num.workgroups.i32(i32)
declare i32 @llvm.spv.workgroup.size.i32(i32)
declare i32 @llvm.spv.group.id.i32(i32)
declare i32 @llvm.spv.thread.id.in.group.i32(i32)
declare i32 @llvm.spv.thread.id.i32(i32)
declare i32 @llvm.spv.global.size.i32(i32)
declare i32 @llvm.spv.global.offset.i32(i32)
declare noundef i32 @llvm.spv.subgroup.size()
declare noundef i32 @llvm.spv.subgroup.max.size()
declare noundef i32 @llvm.spv.num.subgroups()
declare noundef i32 @llvm.spv.subgroup.id()
declare noundef i32 @llvm.spv.subgroup.local.invocation.id()
