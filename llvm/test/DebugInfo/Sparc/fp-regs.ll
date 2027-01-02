; RUN: llc -mtriple=sparcv9 -mattr=+hard-quad-float -filetype=obj < %s \
; RUN:   | llvm-dwarfdump --debug-info - | FileCheck %s

; The registers above %f31 have no single-precision halves, so a double in one
; is not split into pieces.

; CHECK:      DW_OP_regx F7)
; CHECK-NEXT: DW_AT_name ("single")
; CHECK:      DW_OP_regx F8, DW_OP_piece 0x4, DW_OP_regx F9, DW_OP_piece 0x4)
; CHECK-NEXT: DW_AT_name ("low")
; CHECK:      DW_OP_regx D17)
; CHECK-NEXT: DW_AT_name ("high")
; CHECK:      DW_OP_regx D18, DW_OP_piece 0x8, DW_OP_regx D19, DW_OP_piece 0x8)
; CHECK-NEXT: DW_AT_name ("quad")

define void @f() !dbg !5 {
  %s = call float asm sideeffect "", "={f7}"(), !dbg !14
    #dbg_value(float %s, !8, !DIExpression(), !14)
  %l = call double asm sideeffect "", "={f8}"(), !dbg !14
    #dbg_value(double %l, !9, !DIExpression(), !14)
  %h = call double asm sideeffect "", "={f34}"(), !dbg !14
    #dbg_value(double %h, !10, !DIExpression(), !14)
  %q = call fp128 asm sideeffect "", "={f36}"(), !dbg !14
    #dbg_value(fp128 %q, !11, !DIExpression(), !14)
  call void asm sideeffect "", "{f7},{f8},{f34},{f36}"(float %s, double %l, double %h, fp128 %q), !dbg !14
  ret void, !dbg !14
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DISubroutineType(types: !{null})
!5 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !7)
!7 = !{!8, !9, !10, !11}
!8 = !DILocalVariable(name: "single", scope: !5, file: !1, line: 2, type: !12)
!9 = !DILocalVariable(name: "low", scope: !5, file: !1, line: 3, type: !13)
!10 = !DILocalVariable(name: "high", scope: !5, file: !1, line: 4, type: !13)
!11 = !DILocalVariable(name: "quad", scope: !5, file: !1, line: 5, type: !15)
!12 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!13 = !DIBasicType(name: "double", size: 64, encoding: DW_ATE_float)
!14 = !DILocation(line: 6, scope: !5)
!15 = !DIBasicType(name: "long double", size: 128, encoding: DW_ATE_float)
