; RUN: opt -passes='print<debug-ata>' -disable-output < %s 2>&1 | FileCheck %s

; CHECK: DEF Var=[1] Expr=!DIExpression() Values=(a )

target datalayout = "p1:64:64:64:32"

define void @f() !dbg !2 {
  %a = alloca i32, addrspace(1), !DIAssignID !7
    #dbg_assign(i32 poison, !6, !DIExpression(), !7, ptr addrspace(1) %a, !DIExpression(), !8)
  ret void
}

!llvm.dbg.cu = !{!4}
!llvm.module.flags = !{!0, !1}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = !{i32 7, !"debug-info-assignment-tracking", i1 true}
!2 = distinct !DISubprogram(type: !3, unit: !4, spFlags: DISPFlagDefinition)
!3 = !DISubroutineType(types: null)
!4 = distinct !DICompileUnit(language: DW_LANG_C, file: !5, emissionKind: FullDebug)
!5 = !DIFile(filename: "t.c", directory: "")
!6 = !DILocalVariable(name: "x", scope: !2)
!7 = distinct !DIAssignID()
!8 = !DILocation(scope: !2)
