; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; RedundantInstrElimination replaces the zxth because its only user, mpyu,
; reads only the low 16 bits. A #dbg_value of the zxth result must not keep it.

; CHECK-LABEL: f3:
; CHECK-NOT: zxth
; CHECK: mpyu(r0.l,r{{[0-9]+}}.l)

define i32 @f3(i32 %a, i32 %b, i32 %c) !dbg !5 {
entry:
  %y = and i32 %a, 65535, !dbg !11
    #dbg_value(i32 %y, !10, !DIExpression(), !11)
  %tobool.not = icmp eq i32 %c, 0, !dbg !11
  %inc = zext i1 %tobool.not to i32, !dbg !11
  %b.inc = add i32 %b, %inc, !dbg !11
  %m = tail call i32 @llvm.hexagon.M2.mpyu.ll.s0(i32 %y, i32 %b.inc), !dbg !11
  ret i32 %m, !dbg !11
}

declare i32 @llvm.hexagon.M2.mpyu.ll.s0(i32, i32)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{}
!5 = distinct !DISubprogram(name: "f3", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !4)
!6 = !DISubroutineType(types: !7)
!7 = !{!8, !8, !8, !9}
!8 = !DIBasicType(name: "unsigned int", size: 32, encoding: DW_ATE_unsigned)
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !DILocalVariable(name: "y", scope: !5, file: !1, line: 3, type: !8)
!11 = !DILocation(line: 3, scope: !5)
