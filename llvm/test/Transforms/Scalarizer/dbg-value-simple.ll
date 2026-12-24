; RUN: opt %s -passes='function(scalarizer,verify)' -S | FileCheck %s

; A dbg_value on a vector whose users are all scalarized (no phi involved). The
; vector is not needed in gathered form, so no gathered value is kept. The
; record must be split into one dbg_value per component rather than becoming
; poison.

define float @simple(<4 x float> %a, <4 x float> %b) !dbg !5 {
; CHECK-LABEL: @simple(
; CHECK:         %v.i0 = fadd float %a.i0, %b.i0
; CHECK:         %v.i1 = fadd float %a.i1, %b.i1
; CHECK:         %v.i2 = fadd float %a.i2, %b.i2
; CHECK:         %v.i3 = fadd float %a.i3, %b.i3
; CHECK-NEXT:    #dbg_value(float %v.i0, ![[VAR:[0-9]+]], !DIExpression(DW_OP_LLVM_fragment, 0, 32),
; CHECK-NEXT:    #dbg_value(float %v.i1, ![[VAR]], !DIExpression(DW_OP_LLVM_fragment, 32, 32),
; CHECK-NEXT:    #dbg_value(float %v.i2, ![[VAR]], !DIExpression(DW_OP_LLVM_fragment, 64, 32),
; CHECK-NEXT:    #dbg_value(float %v.i3, ![[VAR]], !DIExpression(DW_OP_LLVM_fragment, 96, 32),
; CHECK-NOT:     #dbg_value
; CHECK:         ret float
  %v = fadd <4 x float> %a, %b
    #dbg_value(<4 x float> %v, !9, !DIExpression(), !11)
  %e0 = extractelement <4 x float> %v, i64 0
  %e1 = extractelement <4 x float> %v, i64 1
  %e2 = extractelement <4 x float> %v, i64 2
  %e3 = extractelement <4 x float> %v, i64 3
  %s0 = fadd float %e0, %e1
  %s1 = fadd float %e2, %e3
  %r = fadd float %s0, %s1
  ret float %r
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, enums: !2)
!1 = !DIFile(filename: "dbg-value-simple.c", directory: "/")
!2 = !{}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 2, !"Dwarf Version", i32 4}
!5 = distinct !DISubprogram(name: "simple", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!6 = !DISubroutineType(types: !2)
!7 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!8 = !DICompositeType(tag: DW_TAG_array_type, baseType: !7, size: 128, elements: !10)
!9 = !DILocalVariable(name: "vec", scope: !5, file: !1, line: 2, type: !8)
!10 = !{!12}
!11 = !DILocation(line: 2, scope: !5)
!12 = !DISubrange(count: 4)
