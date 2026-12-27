; RUN: llc --verify-machineinstrs -O2 -mtriple=spirv64-unknown-unknown --asm-verbose=0 --spirv-ext=+SPV_KHR_non_semantic_info %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc --verify-machineinstrs -O2 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_non_semantic_info %s -o - -filetype=obj | spirv-val %}

; Debug records stay ahead of merge instructions when machine passes hoist,
; sink and clone instructions around them.

; CHECK-DAG: %[[#EXT:]] = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"
; CHECK-DAG: %[[#VOID:]] = OpTypeVoid
; CHECK-DAG: %[[#INAME:]] = OpString "i"
; CHECK-DAG: %[[#SUMNAME:]] = OpString "sum"
; CHECK-DAG: %[[#XNAME:]] = OpString "x"
; CHECK-DAG: %[[#IVAR:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugLocalVariable %[[#INAME]]
; CHECK-DAG: %[[#SUMVAR:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugLocalVariable %[[#SUMNAME]]
; CHECK-DAG: %[[#XVAR:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugLocalVariable %[[#XNAME]]

; MachineCSE hoists the `or` into the loop header.
; CHECK-LABEL: OpFunction %
; CHECK:      %[[#I:]] = OpPhi
; CHECK-NOT:  OpLabel
; CHECK:      DebugValue %[[#IVAR]] %[[#I]]
; CHECK-NOT:  OpLabel
; CHECK:      %[[#OR:]] = OpBitwiseOr
; CHECK-NOT:  OpLabel
; CHECK:      OpLoopMerge
; CHECK-NEXT: OpBranchConditional
; CHECK:      DebugValue %[[#IVAR]] %[[#OR]]

; MachineSink moves the `add` and its debug record out of the selection header.
; CHECK-LABEL: OpFunction %
; CHECK:      %[[#X:]] = OpFunctionParameter
; CHECK:      %[[#X:]] = OpFunctionParameter
; CHECK:      DebugValue %[[#XVAR]] %[[#X]]
; CHECK-NEXT: OpSelectionMerge
; CHECK-NEXT: OpBranchConditional
; CHECK-NEXT: %[[#]] = OpLabel
; CHECK:      %[[#SUM:]] = OpIAdd
; CHECK-NEXT: OpExtInst %[[#VOID]] %[[#EXT]] DebugValue %[[#SUMVAR]] %[[#SUM]]

target triple = "spirv64-unknown-unknown"

define spir_kernel void @loop(i1 %c, ptr addrspace(1) %out) !dbg !5 {
entry:
  br label %header, !dbg !8

exit:
  %r = or i64 %i, 1, !dbg !8
    #dbg_value(i64 %r, !9, !DIExpression(), !8)
  store i64 %r, ptr addrspace(1) %out, align 8, !dbg !8
  ret void, !dbg !8

header:
  %i = phi i64 [ %i.next, %latch ], [ 0, %entry ]
  call void (...) @llvm.spv.loop.merge(ptr blockaddress(@loop, %exit), ptr blockaddress(@loop, %latch), i32 0), !dbg !8
    #dbg_value(i64 %i, !10, !DIExpression(), !8)
  br i1 %c, label %latch, label %exit, !dbg !8

latch:
  %i.next = or i64 %i, 1, !dbg !8
    #dbg_value(i64 %i.next, !10, !DIExpression(), !8)
  br label %header, !dbg !8
}

define spir_kernel void @selection(i1 %c, i64 %x, ptr addrspace(1) %out) !dbg !11 {
entry:
  %sum = add i64 %x, 1, !dbg !12
  call void @llvm.spv.selection.merge.p0(ptr blockaddress(@selection, %end), i32 0), !dbg !12
    #dbg_value(i64 %sum, !13, !DIExpression(), !12)
    #dbg_value(i64 %x, !14, !DIExpression(), !12)
  br i1 %c, label %then, label %end, !dbg !12

then:
  store i64 %sum, ptr addrspace(1) %out, align 8, !dbg !12
  br label %end, !dbg !12

end:
  ret void, !dbg !12
}

declare void @llvm.spv.loop.merge(...)
declare void @llvm.spv.selection.merge.p0(ptr, i32 immarg)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "debug-value-merge-region-opt.c", directory: "/src")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !6)
!5 = distinct !DISubprogram(name: "loop", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!6 = !{null}
!7 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
!8 = !DILocation(line: 2, column: 1, scope: !5)
!9 = !DILocalVariable(name: "r", scope: !5, file: !1, line: 2, type: !7)
!10 = !DILocalVariable(name: "i", scope: !5, file: !1, line: 2, type: !7)
!11 = distinct !DISubprogram(name: "selection", scope: !1, file: !1, line: 11, type: !4, scopeLine: 11, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!12 = !DILocation(line: 12, column: 1, scope: !11)
!13 = !DILocalVariable(name: "sum", scope: !11, file: !1, line: 12, type: !7)
!14 = !DILocalVariable(name: "x", scope: !11, file: !1, line: 12, type: !7)
