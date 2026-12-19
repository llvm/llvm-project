; RUN: llc -mtriple=riscv64 -global-isel -verify-machineinstrs -o /dev/null %s
; RUN: llc -mtriple=riscv64 -global-isel -stop-after=riscv-prelegalizer-combiner \
; RUN:   -o - %s | FileCheck %s

; The combine erases the inner shift and the logic op, so their debug users
; must not keep referring to the erased definitions.

; CHECK-COUNT-2: DBG_VALUE $noreg, $noreg
; CHECK-NOT: DBG_VALUE %

define i64 @f(i64 %x) !dbg !6 {
  %a = shl i64 %x, 1
    #dbg_value(i64 %a, !9, !DIExpression(), !11)
  %d = or i64 %a, %x
    #dbg_value(i64 %d, !10, !DIExpression(), !11)
  %e = shl i64 %d, 1
  ret i64 %e
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "t.c", directory: "/")
!3 = !{i32 2, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!6 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !7, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!7 = !DISubroutineType(types: !8)
!8 = !{null}
!9 = !DILocalVariable(name: "a", scope: !6, file: !1, line: 2)
!10 = !DILocalVariable(name: "d", scope: !6, file: !1, line: 3)
!11 = !DILocation(line: 2, scope: !6)
