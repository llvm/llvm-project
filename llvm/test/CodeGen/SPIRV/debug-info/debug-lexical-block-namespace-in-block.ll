; RUN: llc --verify-machineinstrs -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_non_semantic_info %s -o %t.spt
; RUN: FileCheck %s --input-file %t.spt
; RUN: %if spirv-tools %{ llc --verify-machineinstrs --spirv-ext=+SPV_KHR_non_semantic_info -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; DINamespace parented by a function-body DILexicalBlock. Clang never emits this for C++;

; CHECK-DAG: %[[#FNNAME:]] = OpString "fn"
; CHECK-DAG: %[[#NSNAME:]] = OpString "weird"
; CHECK-DAG: %[[#SNAME:]] = OpString "S"
; CHECK-DAG: %[[#MNAME:]] = OpString "m"
; CHECK: %[[#DF:]] = OpExtInst %[[#]] %[[#]] DebugFunction %[[#FNNAME]]
; CHECK: %[[#BLOCK:]] = OpExtInst %[[#]] %[[#]] DebugLexicalBlock %[[#]] %[[#]] %[[#]] %[[#DF]]{{$}}
; CHECK: %[[#NS:]] = OpExtInst %[[#]] %[[#]] DebugLexicalBlock %[[#]] %[[#]] %[[#]] %[[#BLOCK]] %[[#NSNAME]]
; CHECK: %[[#M:]] = OpExtInst %[[#]] %[[#]] DebugTypeMember %[[#MNAME]]
; CHECK: DebugTypeComposite %[[#SNAME]] %[[#]] %[[#]] %[[#]] %[[#]] %[[#NS]] %[[#]] %[[#]] %[[#]] %[[#M]]

target triple = "spirv64-unknown-unknown"

define spir_func void @fn() !dbg !5 {
entry:
  ret void, !dbg !11
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, retainedTypes: !20, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "namespace-in-block.cpp", directory: "/src")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}

!4 = !DISubroutineType(types: !6)
!6 = !{null}
!7 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)

!5 = distinct !DISubprogram(name: "fn", scope: !1, file: !1, line: 1, type: !4, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!10 = distinct !DILexicalBlock(scope: !5, file: !1, line: 2, column: 3)
!11 = !DILocation(line: 2, column: 3, scope: !10)
!8 = !DINamespace(name: "weird", scope: !10)

!20 = !{!21}
!21 = !DICompositeType(tag: DW_TAG_structure_type, name: "S", scope: !8, file: !1, line: 4, size: 32, elements: !23, identifier: "_ZTS1S")
!23 = !{!24}
!24 = !DIDerivedType(tag: DW_TAG_member, name: "m", scope: !21, file: !1, line: 5, baseType: !7, size: 32)
