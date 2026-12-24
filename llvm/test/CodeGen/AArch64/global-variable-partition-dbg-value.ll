; RUN: llc -mtriple=aarch64 -partition-static-data-sections -data-sections \
; RUN:     %s -o - | FileCheck %s

; A #dbg_value that refers to a global is not a use of it for static data
; partitioning. Both globals are used only in the cold block of @hot.
; @hot_dbg also has a #dbg_value in the hot entry block of @hot, and
; @noprof_dbg one in @noprof, which has no profile data. Both stay unlikely.

; CHECK-DAG: .section .rodata.unlikely.hot_dbg,
; CHECK-DAG: .section .rodata.unlikely.noprof_dbg,

@hot_dbg = internal constant [4 x i8] c"hot\00"
@noprof_dbg = internal constant [7 x i8] c"noprof\00"

declare void @use(ptr)

define void @hot(i1 %c) !prof !13 !dbg !18 {
entry:
    #dbg_value(ptr @hot_dbg, !21, !DIExpression(), !23)
  br i1 %c, label %cold, label %exit, !prof !14

cold:
  call void @use(ptr @hot_dbg)
  call void @use(ptr @noprof_dbg)
  br label %exit

exit:
  ret void
}

define void @noprof() !dbg !19 {
    #dbg_value(ptr @noprof_dbg, !22, !DIExpression(), !24)
  ret void
}

!llvm.module.flags = !{!0, !15}
!llvm.dbg.cu = !{!16}

!0 = !{i32 1, !"ProfileSummary", !1}
!1 = !{!2, !3, !4, !5, !6, !7, !8, !9}
!2 = !{!"ProfileFormat", !"InstrProf"}
!3 = !{!"TotalCount", i64 1460617}
!4 = !{!"MaxCount", i64 849536}
!5 = !{!"MaxInternalCount", i64 32769}
!6 = !{!"MaxFunctionCount", i64 849536}
!7 = !{!"NumCounts", i64 23784}
!8 = !{!"NumFunctions", i64 3301}
!9 = !{!"DetailedSummary", !10}
!10 = !{!11, !12}
!11 = !{i32 990000, i64 166, i32 73}
!12 = !{i32 999999, i64 3, i32 1463}
!13 = !{!"function_entry_count", i64 100000}
!14 = !{!"branch_weights", i32 1, i32 99999}
!15 = !{i32 2, !"Debug Info Version", i32 3}
!16 = distinct !DICompileUnit(language: DW_LANG_C11, file: !17, emissionKind: FullDebug)
!17 = !DIFile(filename: "t.c", directory: "/")
!18 = distinct !DISubprogram(name: "hot", scope: !17, file: !17, type: !20, spFlags: DISPFlagDefinition, unit: !16)
!19 = distinct !DISubprogram(name: "noprof", scope: !17, file: !17, type: !20, spFlags: DISPFlagDefinition, unit: !16)
!20 = !DISubroutineType(types: !{})
!21 = !DILocalVariable(name: "p", scope: !18, file: !17)
!22 = !DILocalVariable(name: "q", scope: !19, file: !17)
!23 = !DILocation(line: 2, scope: !18)
!24 = !DILocation(line: 2, scope: !19)
