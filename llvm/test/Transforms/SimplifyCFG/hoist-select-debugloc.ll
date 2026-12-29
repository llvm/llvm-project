; RUN: opt -passes=simplifycfg -S < %s | FileCheck %s
;
; When hoistSuccIdenticalTerminatorToSwitchOrIf hoists the identical
; terminators of the two arms, it replaces the PHIs of the common successor by
; selects. A select takes the location of the conditional branch (line 19),
; like foldTwoEntryPHINode, not the merged location of the hoisted terminators
; (line 21): when the arms are copies made by jump threading from a different
; source line or inline instance, that location belongs to unrelated code, and
; a sample profile charges the select to the wrong line. When the branch has no
; location, the select keeps the merged location (line 31). When the arms are
; copies of an inline instance (line 5 of callee, inlined at line 43), the
; select takes the branch's location in the caller (line 41), without inlinedAt.

; CHECK-LABEL: @branch_loc(
; CHECK:       %a.b = select i1 %c, float %a, float %b, !dbg [[L19:![0-9]+]]
define float @branch_loc(i1 %c, float %a, float %b) !dbg !4 {
entry:
  br i1 %c, label %t, label %e, !dbg !8
t:
  br label %exit, !dbg !9
e:
  br label %exit, !dbg !9
exit:
  %p = phi float [ %a, %t ], [ %b, %e ]
  ret float %p
}

; CHECK-LABEL: @no_branch_loc(
; CHECK:       %a.b = select i1 %c, float %a, float %b, !dbg [[L31:![0-9]+]]
define float @no_branch_loc(i1 %c, float %a, float %b) !dbg !5 {
entry:
  br i1 %c, label %t, label %e
t:
  br label %exit, !dbg !10
e:
  br label %exit, !dbg !10
exit:
  %p = phi float [ %a, %t ], [ %b, %e ]
  ret float %p
}

; CHECK-LABEL: @inlined_arms(
; CHECK:       %a.b = select i1 %c, float %a, float %b, !dbg [[L41:![0-9]+]]
define float @inlined_arms(i1 %c, float %a, float %b) !dbg !11 {
entry:
  br i1 %c, label %t, label %e, !dbg !12
t:
  br label %exit, !dbg !14
e:
  br label %exit, !dbg !14
exit:
  %p = phi float [ %a, %t ], [ %b, %e ]
  ret float %p
}

; CHECK-DAG: [[L19]] = !DILocation(line: 19,
; CHECK-DAG: [[L31]] = !DILocation(line: 31,
; CHECK-DAG: [[L41]] = !DILocation(line: 41, column: 3, scope: {{![0-9]+}})

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}
!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly)
!1 = !DIFile(filename: "t.cpp", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = distinct !DISubprogram(name: "branch_loc", scope: !1, file: !1, line: 18, type: !6, scopeLine: 18, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!5 = distinct !DISubprogram(name: "no_branch_loc", scope: !1, file: !1, line: 28, type: !6, scopeLine: 28, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!6 = !DISubroutineType(types: !7)
!7 = !{}
!8 = !DILocation(line: 19, column: 3, scope: !4)
!9 = !DILocation(line: 21, column: 3, scope: !4)
!10 = !DILocation(line: 31, column: 3, scope: !5)
!11 = distinct !DISubprogram(name: "inlined_arms", scope: !1, file: !1, line: 40, type: !6, scopeLine: 40, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!12 = !DILocation(line: 41, column: 3, scope: !11)
!13 = distinct !DISubprogram(name: "callee", scope: !1, file: !1, line: 4, type: !6, scopeLine: 4, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!14 = !DILocation(line: 5, column: 3, scope: !13, inlinedAt: !15)
!15 = distinct !DILocation(line: 43, column: 5, scope: !11)
