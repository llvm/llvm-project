; RUN: llc --verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --asm-verbose=0 --spirv-ext=+SPV_KHR_non_semantic_info,+SPV_INTEL_unstructured_loop_controls %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc --verify-machineinstrs --spirv-ext=+SPV_KHR_non_semantic_info,+SPV_INTEL_unstructured_loop_controls -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; Debug records sit between each merge intrinsic and its branch.
; NonSemantic.Shader.DebugInfo says DebugDeclare, DebugValue, DebugLine,
; DebugNoLine and DebugFunctionDefinition "cannot come after a 'Merge
; Instruction'", so the records stay ahead of the merge and nothing is left
; between the merge and the branch.

; CHECK-DAG: %[[#EXT:]] = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"
; CHECK-DAG: %[[#VOID:]] = OpTypeVoid
; CHECK-DAG: %[[#CONDNAME:]] = OpString "condition"
; CHECK-DAG: %[[#SLOTNAME:]] = OpString "slot"
; CHECK-DAG: %[[#INRANGENAME:]] = OpString "in_range"
; CHECK-DAG: %[[#NEXTNAME:]] = OpString "next"
; CHECK-DAG: %[[#CONDVAR:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugLocalVariable %[[#CONDNAME]]
; CHECK-DAG: %[[#SLOTVAR:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugLocalVariable %[[#SLOTNAME]]
; CHECK-DAG: %[[#INRANGEVAR:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugLocalVariable %[[#INRANGENAME]]
; CHECK-DAG: %[[#NEXTVAR:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugLocalVariable %[[#NEXTNAME]]
; CHECK-DAG: %[[#EXPR:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugExpression{{ *$}}

; CHECK-LABEL: OpFunction %
; CHECK: %[[#SLOT:]] = OpVariable
; CHECK: %[[#CMP:]] = OpSLessThan
; CHECK: OpExtInst %[[#VOID]] %[[#EXT]] DebugValue %[[#CONDVAR]] %[[#CMP]] %[[#EXPR]]{{ *$}}
; CHECK: OpExtInst %[[#VOID]] %[[#EXT]] DebugDeclare %[[#SLOTVAR]] %[[#SLOT]] %[[#EXPR]]{{ *$}}
; CHECK: OpSelectionMerge
; CHECK-NEXT: OpBranchConditional

; CHECK-LABEL: OpFunction %
; CHECK: %[[#INRANGE:]] = OpSLessThan
; CHECK: OpExtInst %[[#VOID]] %[[#EXT]] DebugValue %[[#INRANGEVAR]] %[[#INRANGE]] %[[#EXPR]]{{ *$}}
; CHECK: OpLoopMerge
; CHECK-NEXT: OpBranchConditional

; CHECK-LABEL: OpFunction %
; CHECK: %[[#NEXT:]] = OpIAdd
; CHECK: OpExtInst %[[#VOID]] %[[#EXT]] DebugValue %[[#NEXTVAR]] %[[#NEXT]] %[[#EXPR]]{{ *$}}
; CHECK: OpLoopControlINTEL Unroll
; CHECK-NEXT: OpBranchConditional

target triple = "spirv64-unknown-unknown"

define spir_func i32 @if_else(i32 %x) !dbg !5 {
entry:
  %slot = alloca i32, align 4
  store i32 %x, ptr %slot, align 4
  %cmp = icmp slt i32 %x, 0, !dbg !8
  call void @llvm.spv.selection.merge.p0(ptr blockaddress(@if_else, %merge), i32 0), !dbg !14
    #dbg_value(i1 %cmp, !16, !DIExpression(), !14)
    #dbg_declare(ptr %slot, !17, !DIExpression(), !14)
  br i1 %cmp, label %then, label %else, !dbg !13

then:
  br label %merge, !dbg !9

else:
  br label %merge, !dbg !10

merge:
  %r = load i32, ptr %slot, align 4, !dbg !12
  ret i32 %r, !dbg !12
}

define spir_func i32 @loop_merge(i32 %n) !dbg !18 {
entry:
  br label %header, !dbg !19

header:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %cmp = icmp slt i32 %i, %n, !dbg !19
  call void (...) @llvm.spv.loop.merge(ptr blockaddress(@loop_merge, %exit), ptr blockaddress(@loop_merge, %body), i32 0), !dbg !19
    #dbg_value(i1 %cmp, !20, !DIExpression(), !19)
  br i1 %cmp, label %body, label %exit, !dbg !19

body:
  %next = add i32 %i, 1, !dbg !19
  br label %header, !dbg !19

exit:
  ret i32 %i, !dbg !19
}

define spir_func i32 @loop_control(i32 %n) !dbg !21 {
entry:
  br label %header, !dbg !22

header:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %next = add i32 %i, 1, !dbg !22
  %cmp = icmp slt i32 %i, %n, !dbg !22
  call void (...) @llvm.spv.loop.control.intel(i32 1), !dbg !22
    #dbg_value(i32 %next, !23, !DIExpression(), !22)
  br i1 %cmp, label %body, label %exit, !dbg !22

body:
  br label %header, !dbg !22

exit:
  ret i32 %i, !dbg !22
}

declare void @llvm.spv.selection.merge.p0(ptr, i32 immarg)
declare void @llvm.spv.loop.merge(...)
declare void @llvm.spv.loop.control.intel(...)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "debug-value-merge-region.c", directory: "/src")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !6)
!6 = !{!7, !7}
!7 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = distinct !DISubprogram(name: "if_else", linkageName: "if_else", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!8 = !DILocation(line: 3, column: 10, scope: !5)
!9 = !DILocation(line: 4, column: 5, scope: !5)
!10 = !DILocation(line: 5, column: 5, scope: !5)
!12 = !DILocation(line: 9, column: 3, scope: !5)
!13 = !DILocation(line: 99, column: 50, scope: !5)
!14 = !DILocation(line: 7, column: 1, scope: !5)
!15 = !DIBasicType(name: "bool", size: 1, encoding: DW_ATE_boolean)
!16 = !DILocalVariable(name: "condition", scope: !5, file: !1, line: 7, type: !15)
!17 = !DILocalVariable(name: "slot", scope: !5, file: !1, line: 8, type: !7)
!18 = distinct !DISubprogram(name: "loop_merge", linkageName: "loop_merge", scope: !1, file: !1, line: 11, type: !4, scopeLine: 11, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!19 = !DILocation(line: 12, column: 3, scope: !18)
!20 = !DILocalVariable(name: "in_range", scope: !18, file: !1, line: 12, type: !15)
!21 = distinct !DISubprogram(name: "loop_control", linkageName: "loop_control", scope: !1, file: !1, line: 21, type: !4, scopeLine: 21, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
!22 = !DILocation(line: 22, column: 3, scope: !21)
!23 = !DILocalVariable(name: "next", scope: !21, file: !1, line: 22, type: !7)
