; RUN: llc -mtriple=powerpc64le-unknown-linux-gnu -verify-machineinstrs -ppc-branch-coalesce < %s | FileCheck %s
; RUN: llc -mtriple=powerpc64le-unknown-linux-gnu -verify-machineinstrs -ppc-branch-coalesce \
; RUN:   -stop-after=ppc-branch-coalescing < %s | FileCheck %s --check-prefix=MIR

; Debug values of the PHIs must not stop the two branches from being
; coalesced: the code is the same as in branch_coalesce.ll. The debug values
; move down with the PHIs they read.

; MIR-LABEL: name: testBranchCoal
; MIR:       bb.0.entry:
; MIR-NOT:   DBG_VALUE
; MIR:       BCC
; MIR:       [[T1:%[0-9]+]]:f8rc = PHI
; MIR-NEXT:  [[T2:%[0-9]+]]:f8rc = PHI
; MIR-NEXT:  PHI
; MIR-NEXT:  DBG_VALUE [[T1]]
; MIR-NEXT:  DBG_VALUE [[T2]]

define double @testBranchCoal(double %a, double %b, double %c, i32 %x) !dbg !4 {
; CHECK-LABEL: testBranchCoal:
; CHECK:       cmplwi 6, 0
; CHECK-NOT:   {{bne|beq}}
; CHECK:       beq 0, .LBB0_2
; CHECK-NOT:   {{bne|beq}}
; CHECK:       blr
entry:
  %test = icmp eq i32 %x, 0
  %tmp1 = select i1 %test, double %a, double 2.000000e-03
    #dbg_value(double %tmp1, !6, !DIExpression(), !8)
  %tmp2 = select i1 %test, double %b, double 0.000000e+00
    #dbg_value(double %tmp2, !7, !DIExpression(), !8)
  %tmp3 = select i1 %test, double %c, double 5.000000e-03
  %res1 = fadd double %tmp1, %tmp2
  %result = fadd double %res1, %tmp3
  ret double %result
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !DISubroutineType(types: !{})
!4 = distinct !DISubprogram(name: "testBranchCoal", scope: !1, file: !1, line: 1, type: !3, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DIBasicType(name: "double", size: 64, encoding: DW_ATE_float)
!6 = !DILocalVariable(name: "t1", scope: !4, file: !1, line: 1, type: !5)
!7 = !DILocalVariable(name: "t2", scope: !4, file: !1, line: 1, type: !5)
!8 = !DILocation(line: 1, scope: !4)
