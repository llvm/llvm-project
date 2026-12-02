; RUN: llc -mtriple=x86_64-unknown-linux-gnu -O0 -filetype=obj -dwarf-version=4 < %s | llvm-dwarfdump --debug-info - | FileCheck %s
; RUN: llc -mtriple=x86_64-unknown-linux-gnu -O0 -filetype=obj -dwarf-version=5 < %s | llvm-dwarfdump --debug-info - | FileCheck %s

; SelectionDAG copies %dil into %al before the first DBG_VALUE. The
; parameter's location must start after the three-byte movb instruction.

; CHECK: DW_TAG_subprogram
; CHECK: DW_AT_name ("parameter_copy")
; CHECK: DW_TAG_formal_parameter
; CHECK: DW_AT_location (
; CHECK-NEXT: [0x0000000000000003, 0x0000000000000004): DW_OP_reg0 RAX)
; CHECK: DW_AT_name ("arg")

define signext i8 @parameter_copy(i8 signext %arg) !dbg !3 {
entry:
    #dbg_value(i8 %arg, !7, !DIExpression(), !8)
  ret i8 %arg, !dbg !9
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}

!0 = distinct !DICompileUnit(language: DW_LANG_C, file: !1, producer: "llvm", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "parameter-location-prologue.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = distinct !DISubprogram(name: "parameter_copy", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!4 = !DISubroutineType(types: !5)
!5 = !{!6, !6}
!6 = !DIBasicType(name: "signed char", size: 8, encoding: DW_ATE_signed_char)
!7 = !DILocalVariable(name: "arg", arg: 1, scope: !3, file: !1, line: 1, type: !6)
!8 = !DILocation(line: 1, scope: !3)
!9 = !DILocation(line: 2, column: 3, scope: !3)
