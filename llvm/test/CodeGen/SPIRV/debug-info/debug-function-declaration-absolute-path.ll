; RUN: llc --verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_non_semantic_info %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc --verify-machineinstrs --spirv-ext=+SPV_KHR_non_semantic_info -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; Forward declaration for a source file whose path is already absolute in the
; debug metadata (not split into directory and filename). The full path is emitted
; unchanged in DebugSource and DebugFunctionDeclaration.

; CHECK-DAG: %[[#EXT:]] = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"
; CHECK-DAG: %[[#VOID:]] = OpTypeVoid
; CHECK-DAG: %[[#I32:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#PATH:]] = OpString "{{[/\\]}}AAAAAAAAAA{{[/\\]}}BBBBBBBB{{[/\\]}}CCCCCCCCC{{[/\\]}}abs-path-decl.c"
; CHECK-DAG: %[[#NAME:]] = OpString "abs_decl"
; CHECK-DAG: %[[#C100:]] = OpConstant %[[#I32]] 100
; CHECK-DAG: %[[#C5:]] = OpConstant %[[#I32]] 5
; CHECK-DAG: %[[#C0:]] = OpConstant %[[#I32]] 0
; CHECK-DAG: %[[#C10:]] = OpConstant %[[#I32]] 10
; CHECK-DAG: %[[#C128:]] = OpConstant %[[#I32]] 128
; CHECK-DAG: %[[#DS:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugSource %[[#PATH]]
; CHECK-DAG: %[[#CU:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugCompilationUnit %[[#C100]] %[[#C5]] %[[#DS]] %[[#C0]]
; CHECK-DAG: %[[#TF:]] = OpExtInst %[[#VOID]] %[[#EXT]] DebugTypeFunction %[[#C0]] %[[#VOID]]
; CHECK-DAG: OpExtInst %[[#VOID]] %[[#EXT]] DebugFunctionDeclaration %[[#NAME]] %[[#TF]] %[[#DS]] %[[#C10]] %[[#C0]] %[[#CU]] %[[#NAME]] %[[#C128]]

target triple = "spirv64-unknown-unknown"

define spir_func void @defined() !dbg !9 {
entry:
  ret void
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3, !4, !5}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None, retainedTypes: !10)
!1 = !DIFile(filename: "/AAAAAAAAAA/BBBBBBBB/CCCCCCCCC/abs-path-decl.c", directory: "", checksumkind: CSK_MD5, checksum: "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 1, !"wchar_size", i32 4}
!5 = !{i32 7, !"frame-pointer", i32 2}

!6 = !DISubroutineType(cc: DW_CC_LLVM_SpirFunction, types: !7)
!7 = !{}
!10 = !{!11}

!11 = !DISubprogram(name: "abs_decl", linkageName: "abs_decl", scope: !1, file: !1, line: 10, type: !6, scopeLine: 10, flags: DIFlagPrototyped, spFlags: 0)
!9 = distinct !DISubprogram(name: "defined", linkageName: "defined", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition, unit: !0)
