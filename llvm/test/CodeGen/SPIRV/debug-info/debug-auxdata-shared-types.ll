; Types that only the debug info and the AuxData records use must be declared
; once.

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown \
; RUN:   --spirv-ext=+SPV_KHR_non_semantic_info,+SPV_KHR_relaxed_extended_instruction \
; RUN:   -spirv-preserve-auxdata %s -o - | FileCheck %s \
; RUN:   --implicit-check-not=OpTypeVoid --implicit-check-not='OpTypeInt 32' \
; RUN:   --implicit-check-not=OpTypeFloat
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown \
; RUN:   --spirv-ext=+SPV_KHR_non_semantic_info,+SPV_KHR_relaxed_extended_instruction \
; RUN:   -spirv-preserve-auxdata %s -o - -filetype=obj | not spirv-val 2>&1 | FileCheck %s --check-prefix=VAL %}

; CHECK: OpTypeVoid
; CHECK: OpTypeInt 32 0
; CHECK: OpTypeFloat 32
; FIXME: The AuxData records declare the three types again.
; CHECK: OpTypeVoid
; CHECK: OpTypeInt 32 0
; CHECK: OpTypeFloat 32

; VAL: error: {{.*}}Duplicate non-aggregate type declarations are not allowed

@a = addrspace(1) global i8 0, !some.md !10, !other.md !11

define spir_func i8 @f() !dbg !4 {
    #dbg_value(float 1.5, !8, !DIExpression(), !7)
  ret i8 0, !dbg !7
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", emissionKind: FullDebug)
!1 = !DIFile(filename: "a.c", directory: "/tmp")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = distinct !DISubprogram(name: "f", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0, retainedNodes: !{})
!5 = !DISubroutineType(types: !6)
!6 = !{!12}
!7 = !DILocation(line: 2, column: 1, scope: !4)
!8 = !DILocalVariable(name: "x", scope: !4, file: !1, line: 2, type: !9)
!9 = !DIBasicType(name: "float", size: 32, encoding: DW_ATE_float)
!10 = !{i32 77}
!11 = !{float 2.0}
!12 = !DIBasicType(name: "char", size: 8, encoding: DW_ATE_signed_char)
