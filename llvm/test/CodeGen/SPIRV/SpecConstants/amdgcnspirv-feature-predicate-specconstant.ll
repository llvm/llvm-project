; RUN: llc -O0 --verify-machineinstrs -mtriple=spirv64-amd-amdhsa %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-amd-amdhsa %s -o - -filetype=obj | spirv-val %}

; CHECK: OpName %[[#KERNEL:]] "kernel"
; CHECK: OpName %[[#FEATURE_PREDICATE_IDS:]] "llvm.amdgcn.feature.predicate.ids"
; CHECK: OpName %[[#G:]] "g"
; CHECK: OpName %[[#SET_FPENV_I64:]] "spirv.llvm_set_fpenv_i64"
; CHECK: OpName %[[#ASHR_PK_I8_I32:]] "spirv.llvm_amdgcn_ashr_pk_i8_i32"
; CHECK: OpName %[[#S_SLEEP_VAR:]] "spirv.llvm_amdgcn_s_sleep_var"
; CHECK: OpName %[[#S_WAIT_EVENT_EXPORT_READY:]] "spirv.llvm_amdgcn_s_wait_event_export_ready"
; CHECK: OpName %[[#S_TTRACEDATA_IMM:]] "spirv.llvm_amdgcn_s_ttracedata_imm"
; CHECK: OpName %[[#P:]] "p"
; CHECK: OpDecorate %[[#IS_GFX950:]] SpecId 8
; CHECK: OpDecorate %[[#IS_GFX1201:]] SpecId 3
; CHECK: OpDecorate %[[#HAS_GFX12_INSTS:]] SpecId 7
; CHECK: OpDecorate %[[#IS_GFX906:]] SpecId 6
; CHECK: OpDecorate %[[#IS_GFX1010:]] SpecId 4
; CHECK: OpDecorate %[[#IS_GFX1101:]] SpecId 5
; CHECK: OpDecorate %[[#IS_GFX1101_1:]] SpecId 5
; CHECK: OpDecorate %[[#IS_GFX1010_1:]] SpecId 4
; CHECK: OpDecorate %[[#IS_GFX1201_1:]] SpecId 3
; CHECK: OpDecorate %[[#HAS_GFX11_INSTS:]] SpecId 0
; CHECK: OpDecorate %[[#HAS_GFX10_INSTS:]] SpecId 2
; CHECK: OpDecorate %[[#HAS_GFX1250_INSTS:]] SpecId 1
; CHECK: OpDecorate %[[#HAS_GFX11_INSTS_1:]] SpecId 0
; CHECK: %[[#VOID:]] = OpTypeVoid
; CHECK: %[[#FN_VOID:]] = OpTypeFunction %[[#VOID]]{{$}}
; CHECK: %[[#I64:]] = OpTypeInt 64 0
; CHECK: %[[#I16:]] = OpTypeInt 16 0
; CHECK: %[[#I32:]] = OpTypeInt 32 0
; CHECK: %[[#BOOL:]] = OpTypeBool
; CHECK: %[[#UCHAR:]] = OpTypeInt 8
; CHECK: %[[#FEATURE_PREDICATE_IDS_MAP_STRLEN:]] = OpConstant %[[#]] 137
; CHECK: %[[#FEATURE_PREDICATE_IDS_MAP_STRTY:]] = OpTypeArray %[[#UCHAR]] %[[#FEATURE_PREDICATE_IDS_MAP_STRLEN]]
; CHECK: %[[#FALSE:]] = OpConstantFalse %[[#BOOL]]
; CHECK: %[[#I16_1:]] = OpConstant %[[#I16]] 1
; CHECK: %[[#I32_8:]] = OpConstant %[[#I32]] 8
; CHECK: %[[#I64_NEG1:]] = OpConstant %[[#I64]] 18446744073709551615
; CHECK: %[[#FEATURE_PREDICATE_IDS_MAP_STRVAL:]] = OpConstantComposite %[[#FEATURE_PREDICATE_IDS_MAP_STRTY]]
; CHECK: %[[#FEATURE_PREDICATE_IDS]] = OpUntypedVariableKHR %[[#]] CrossWorkgroup %[[#FEATURE_PREDICATE_IDS_MAP_STRTY]] %[[#FEATURE_PREDICATE_IDS_MAP_STRVAL]]
; CHECK: %[[#IS_GFX950]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#IS_GFX1201]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#HAS_GFX12_INSTS]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#IS_GFX906]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#IS_GFX1010]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#IS_GFX1101]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#IS_GFX1101_1]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#IS_GFX1010_1]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#IS_GFX1201_1]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#HAS_GFX11_INSTS]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#HAS_GFX10_INSTS]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#HAS_GFX1250_INSTS]] = OpSpecConstantFalse %[[#BOOL]]
; CHECK: %[[#HAS_GFX11_INSTS_1]] = OpSpecConstantFalse %[[#BOOL]]

declare void @llvm.amdgcn.s.monitor.sleep(i16 immarg) addrspace(4)

declare void @llvm.amdgcn.s.sleep(i32 immarg) addrspace(4)

declare i1 @llvm.spv.named.boolean.spec.constant(i32, i1, metadata) addrspace(4)

declare i16 @llvm.amdgcn.ashr.pk.i8.i32(i32, i32, i32) addrspace(4) #3

declare void @llvm.set.fpenv.i64(i64) addrspace(4) #4

declare void @llvm.amdgcn.s.sleep.var(i32) addrspace(4) #5

declare void @llvm.amdgcn.s.wait.event.export.ready() addrspace(4) #5

declare void @llvm.amdgcn.s.ttracedata.imm(i16 immarg) addrspace(4) #6

@p = external addrspace(1) global i32
@g = external addrspace(1) constant i32

define void @kernel() addrspace(4) {
; CHECK-DAG: %[[#KERNEL]] = OpFunction %[[#VOID]] None %[[#FN_VOID]] ; -- Begin function kernel
; CHECK-NEXT: %[[#]] = OpLabel
; CHECK-NEXT: %[[#X:]] = OpLoad %[[#I32]] %[[#G]] Aligned 4
; CHECK-NEXT: OpBranchConditional %[[#IS_GFX950]] %[[#COND_TRUE:]] %[[#COND_FALSE:]]
; CHECK-NEXT: %[[#COND_FALSE]] = OpLabel
; CHECK-NEXT: %[[#]] = OpFunctionCall %[[#VOID]] %[[#SET_FPENV_I64]] %[[#I64_NEG1]]
; CHECK-NEXT: OpBranch %[[#COND_END:]]
; CHECK-NEXT: %[[#COND_TRUE]] = OpLabel
; CHECK-NEXT: %[[#]] = OpFunctionCall %[[#I16]] %[[#ASHR_PK_I8_I32]] %[[#I32_8]] %[[#I32_8]] %[[#I32_8]]
; CHECK-NEXT: OpBranch %[[#COND_END]]
; CHECK-NEXT: %[[#COND_END]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#IS_GFX1201]] %[[#IF_THEN:]] %[[#LOR_LHS_FALSE:]]
; CHECK-NEXT: %[[#LOR_LHS_FALSE]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#HAS_GFX12_INSTS]] %[[#IF_THEN]] %[[#IF_END:]]
; CHECK-NEXT: %[[#IF_THEN]] = OpLabel
; CHECK-NEXT: %[[#]] = OpFunctionCall %[[#VOID]] %[[#S_SLEEP_VAR]] %[[#X]]
; CHECK-NEXT: OpBranch %[[#IF_END]]
; CHECK-NEXT: %[[#IF_END]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#IS_GFX906]] %[[#IF_ELSE:]] %[[#IF_THEN2:]]
; CHECK-NEXT: %[[#IF_THEN2]] = OpLabel
; CHECK-NEXT: %[[#]] = OpFunctionCall %[[#VOID]] %[[#S_WAIT_EVENT_EXPORT_READY]]
; CHECK-NEXT: OpBranch %[[#IF_END6:]]
; CHECK-NEXT: %[[#IF_ELSE]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#IS_GFX1010]] %[[#IF_THEN4:]] %[[#LOR_LHS_FALSE3:]]
; CHECK-NEXT: %[[#LOR_LHS_FALSE3]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#IS_GFX1101]] %[[#IF_THEN4]] %[[#IF_END5:]]
; CHECK-NEXT: %[[#IF_THEN4]] = OpLabel
; CHECK-NEXT: %[[#]] = OpFunctionCall %[[#VOID]] %[[#S_TTRACEDATA_IMM]] %[[#I16_1]]
; CHECK-NEXT: OpBranch %[[#IF_END5]]
; CHECK-NEXT: %[[#IF_END5]] = OpLabel
; CHECK-NEXT: OpBranch %[[#IF_END6]]
; CHECK-NEXT: %[[#IF_END6]] = OpLabel
; CHECK-NEXT: OpBranch %[[#WHILE_COND:]]
; CHECK-NEXT: %[[#WHILE_COND]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#IS_GFX1101_1]] %[[#WHILE_BODY:]] %[[#WHILE_END:]]
; CHECK-NEXT: %[[#WHILE_BODY]] = OpLabel
; CHECK-NEXT: %[[#LD0:]] = OpLoad %[[#I32]] %[[#P]] Aligned 4
; CHECK-NEXT: %[[#ADD:]] = OpIAdd %[[#I32]] %[[#LD0]] %[[#X]]
; CHECK-NEXT: OpStore %[[#P]] %[[#ADD]] Aligned 4
; CHECK-NEXT: OpBranch %[[#WHILE_END]]
; CHECK-NEXT: %[[#WHILE_END]] = OpLabel
; CHECK-NEXT: OpBranch %[[#DO_BODY:]]
; CHECK-NEXT: %[[#DO_BODY]] = OpLabel
; CHECK-NEXT: %[[#LD1:]] = OpLoad %[[#I32]] %[[#P]] Aligned 4
; CHECK-NEXT: %[[#SUB:]] = OpISub %[[#I32]] %[[#LD1]] %[[#X]]
; CHECK-NEXT: OpStore %[[#P]] %[[#SUB]] Aligned 4
; CHECK-NEXT: OpBranch %[[#DO_COND:]]
; CHECK-NEXT: %[[#DO_COND]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#IS_GFX1010_1]] %[[#LAND_RHS:]] %[[#LAND_END:]]
; CHECK-NEXT: %[[#LAND_RHS]] = OpLabel
; CHECK-NEXT: OpBranch %[[#LAND_END]]
; CHECK-NEXT: %[[#LAND_END]] = OpLabel
; CHECK-NEXT: %[[#C:]] = OpPhi %[[#BOOL]] %[[#FALSE]] %[[#DO_COND]] %[[#FALSE]] %[[#LAND_RHS]]
; CHECK-NEXT: OpBranchConditional %[[#C]] %[[#DO_BODY]] %[[#DO_END:]]
; CHECK-NEXT: %[[#DO_END]] = OpLabel
; CHECK-NEXT: OpBranch %[[#FOR_COND:]]
; CHECK-NEXT: %[[#FOR_COND]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#IS_GFX1201_1]] %[[#FOR_BODY:]] %[[#FOR_END:]]
; CHECK-NEXT: %[[#FOR_BODY]] = OpLabel
; CHECK-NEXT: OpBranch %[[#FOR_END]]
; CHECK-NEXT: %[[#FOR_END]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#HAS_GFX11_INSTS]] %[[#IF_THEN10:]] %[[#IF_ELSE11:]]
; CHECK-NEXT: %[[#IF_ELSE11]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#HAS_GFX10_INSTS]] %[[#IF_THEN12:]] %[[#IF_END13:]]
; CHECK-NEXT: %[[#IF_THEN12]] = OpLabel
; CHECK-NEXT: %[[#]] = OpFunctionCall %[[#VOID]] %[[#S_TTRACEDATA_IMM]] %[[#I16_1]]
; CHECK-NEXT: OpBranch %[[#IF_END13]]
; CHECK-NEXT: %[[#IF_END13]] = OpLabel
; CHECK-NEXT: OpBranch %[[#IF_END14:]]
; CHECK-NEXT: %[[#IF_THEN10]] = OpLabel
; CHECK-NEXT: %[[#]] = OpFunctionCall %[[#VOID]] %[[#S_WAIT_EVENT_EXPORT_READY]]
; CHECK-NEXT: OpBranch %[[#IF_END14]]
; CHECK-NEXT: %[[#IF_END14]] = OpLabel
; CHECK-NEXT: OpBranch %[[#DO_BODY15:]]
; CHECK-NEXT: %[[#DO_BODY15]] = OpLabel
; CHECK-NEXT: %[[#LD2:]] = OpLoad %[[#I32]] %[[#P]] Aligned 4
; CHECK-NEXT: %[[#SUB16:]] = OpISub %[[#I32]] %[[#LD2]] %[[#X]]
; CHECK-NEXT: OpStore %[[#P]] %[[#SUB16]] Aligned 4
; CHECK-NEXT: OpBranch %[[#DO_COND17:]]
; CHECK-NEXT: %[[#DO_COND17]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#HAS_GFX1250_INSTS]] %[[#LAND_RHS9:]] %[[#LAND_END10:]]
; CHECK-NEXT: %[[#LAND_RHS9]] = OpLabel
; CHECK-NEXT: OpBranch %[[#LAND_END10]]
; CHECK-NEXT: %[[#LAND_END10]] = OpLabel
; CHECK-NEXT: %[[#C1:]] = OpPhi %[[#BOOL]] %[[#FALSE]] %[[#DO_COND17]] %[[#FALSE]] %[[#LAND_RHS9]]
; CHECK-NEXT: OpBranchConditional %[[#C1]] %[[#DO_BODY15]] %[[#DO_END18:]]
; CHECK-NEXT: %[[#DO_END18]] = OpLabel
; CHECK-NEXT: OpBranch %[[#FOR_COND19:]]
; CHECK-NEXT: %[[#FOR_COND19]] = OpLabel
; CHECK-NEXT: OpBranchConditional %[[#HAS_GFX11_INSTS_1]] %[[#]] %[[#]]

entry:
  %x = load i32, ptr addrspace(1) @g
  %is.gfx950. = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !9)
  br i1 %is.gfx950., label %cond.true, label %cond.false
cond.true:
  %0 = call addrspace(4) i16 @llvm.amdgcn.ashr.pk.i8.i32(i32 8, i32 8, i32 8)
  br label %cond.end
cond.false:
  call addrspace(4) void @llvm.set.fpenv.i64(i64 -1)
  br label %cond.end
cond.end:
  %is.gfx1201. = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !10)
  br i1 %is.gfx1201., label %if.then, label %lor.lhs.false
lor.lhs.false:
  %has.gfx12-insts. = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !11)
  br i1 %has.gfx12-insts., label %if.then, label %if.end
if.then:
  call addrspace(4) void @llvm.amdgcn.s.sleep.var(i32 %x)
  br label %if.end
if.end:
  %is.gfx906. = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !12)
  br i1 %is.gfx906., label %if.else, label %if.then2
if.then2:
  call addrspace(4) void @llvm.amdgcn.s.wait.event.export.ready()
  br label %if.end6
if.else:
  %is.gfx1010. = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !13)
  br i1 %is.gfx1010., label %if.then4, label %lor.lhs.false3
lor.lhs.false3:
  %is.gfx1101. = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !14)
  br i1 %is.gfx1101., label %if.then4, label %if.end5
if.then4:
  call addrspace(4) void @llvm.amdgcn.s.ttracedata.imm(i16 1)
  br label %if.end5
if.end5:
  br label %if.end6
if.end6:
  br label %while.cond
while.cond:
  %is.gfx1101.7 = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !14)
  br i1 %is.gfx1101.7, label %while.body, label %while.end
while.body:
  %4 = load i32, ptr addrspace(1) @p
  %add = add i32 %4, %x
  store i32 %add, ptr addrspace(1) @p
  br label %while.end
while.end:
  br label %do.body
do.body:
  %7 = load i32, ptr addrspace(1) @p
  %sub = sub i32 %7, %x
  store i32 %sub, ptr addrspace(1) @p
  br label %do.cond
do.cond:
  %is.gfx1010.8 = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !13)
  br i1 %is.gfx1010.8, label %land.rhs, label %land.end
land.rhs:
  br label %land.end
land.end:
  %c = phi i1 [ false, %do.cond ], [ false, %land.rhs ]
  br i1 %c, label %do.body, label %do.end
do.end:
  br label %for.cond
for.cond:
  %is.gfx1201.9 = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !10)
  br i1 %is.gfx1201.9, label %for.body, label %for.end
for.body:
  br label %for.end
for.inc:
  %9 = load i32, ptr addrspace(1) @p
  %inc = add i32 %9, 1
  store i32 %inc, ptr addrspace(1) @p
  br label %for.cond
for.end:
  %has.gfx11-insts. = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !18)
  br i1 %has.gfx11-insts., label %if.then10, label %if.else11
if.then10:
  call addrspace(4) void @llvm.amdgcn.s.wait.event.export.ready()
  br label %if.end14
if.else11:
  %has.gfx10-insts. = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !19)
  br i1 %has.gfx10-insts., label %if.then12, label %if.end13
if.then12:
  call addrspace(4) void @llvm.amdgcn.s.ttracedata.imm(i16 1)
  br label %if.end13
if.end13:
  br label %if.end14
if.end14:
  br label %do.body15
do.body15:
  %12 = load i32, ptr addrspace(1) @p
  %sub16 = sub i32 %12, %x
  store i32 %sub16, ptr addrspace(1) @p
  br label %do.cond17
do.cond17:
  %has.gfx1250-insts. = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !20)
  br i1 %has.gfx1250-insts., label %land.rhs9, label %land.end10
land.rhs9:
  br label %land.end10
land.end10:
  %c1 = phi i1 [ false, %do.cond17 ], [ false, %land.rhs9 ]
  br i1 %c1, label %do.body15, label %do.end18
do.end18:
  br label %for.cond19
for.cond19:
  %has.gfx11-insts.20 = call addrspace(4) i1 @llvm.spv.named.boolean.spec.constant(i32 -1, i1 false, metadata !18)
  br i1 %has.gfx11-insts.20, label %for.body21, label %for.end24
for.body21:
  br label %for.end24
for.inc22:
  %14 = load i32, ptr addrspace(1) @p
  %inc23 = add i32 %14, 1
  store i32 %inc23, ptr addrspace(1) @p
  br label %for.cond19
for.end24:
  ret void
}

!9 = !{!"is.gfx950"}
!10 = !{!"is.gfx1201"}
!11 = !{!"has.gfx12-insts"}
!12 = !{!"is.gfx906"}
!13 = !{!"is.gfx1010"}
!14 = !{!"is.gfx1101"}
!18 = !{!"has.gfx11-insts"}
!19 = !{!"has.gfx10-insts"}
!20 = !{!"has.gfx1250-insts"}
