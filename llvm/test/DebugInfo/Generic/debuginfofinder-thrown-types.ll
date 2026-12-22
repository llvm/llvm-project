; RUN: opt -passes='print<module-debuginfo>' -disable-output 2>&1 < %s \
; RUN:   | FileCheck %s

; Check that a type referenced via thrownTypes is found by DebugInfoFinder.

; CHECK: Compile unit: DW_LANG_Swift from //repro.swift
; CHECK: Subprogram: f from //repro.swift:2 ('$s5Repro1fyyKF')
; CHECK: Type: DW_TAG_subroutine_type
; CHECK: Type: Error from //repro.swift DW_TAG_structure_type (identifier: '$ss5Error_pD')

define protected swiftcc void @"$s5Repro1fyyKF"(ptr swiftself %0, ptr noalias swifterror captures(none) dereferenceable(8) %1) !dbg !5 {
entry:
  ret void, !dbg !11
}

!llvm.dbg.cu = !{!0}
!llvm.linker.options = !{}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_Swift, file: !1, producer: "Swift", isOptimized: false, runtimeVersion: 6, emissionKind: FullDebug, imports: !2)
!1 = !DIFile(filename: "repro.swift", directory: "/")
!2 = !{}
!3 = !{i32 7, !"Dwarf Version", i32 4}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "f", linkageName: "$s5Repro1fyyKF", scope: !6, file: !1, line: 2, type: !7, scopeLine: 2, spFlags: DISPFlagDefinition, unit: !0, thrownTypes: !9)
!6 = !DIModule(scope: null, name: "Repro", includePath: "/")
!7 = !DISubroutineType(types: !8)
!8 = !{null}
!9 = !{!10}
!10 = !DICompositeType(tag: DW_TAG_structure_type, name: "Error", scope: !6, file: !1, size: 64, elements: !2, runtimeLang: DW_LANG_Swift, identifier: "$ss5Error_pD")
!11 = !DILocation(line: 2, column: 36, scope: !5)
