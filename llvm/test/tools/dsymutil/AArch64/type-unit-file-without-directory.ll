; A file named by an absolute path has no directory. When it is the only file
; of the type unit, the DWARF 5 line table still has to list a directory, or
; the table cannot be parsed and DW_AT_decl_file refers to nothing.
;
; /abs/a.cpp, compiled in /x:
;   struct S { int x; } s;

; RUN: rm -rf %t && split-file %s %t
; RUN: %llc_dwarf -mtriple=arm64-apple-darwin -filetype=obj %t/input.ll -o %t/input.o

; RUN: dsymutil -f --linker=parallel -oso-prepend-path=%t -y %t/input.map -o %t/parallel.dwarf
; RUN: llvm-dwarfdump --verify %t/parallel.dwarf
; RUN: llvm-dwarfdump --debug-info --debug-line %t/parallel.dwarf | FileCheck %s

; CHECK: DW_AT_name ("__artificial_type_unit")
; CHECK: DW_TAG_structure_type
; CHECK: DW_AT_name ("S")
; CHECK: DW_AT_decl_file ("/abs/a.cpp")

; CHECK: debug_line[0x00000000]
; CHECK: include_directories[  0] = ""
; CHECK-NEXT: file_names[  0]:
; CHECK-NEXT: name: "/abs/a.cpp"
; CHECK-NEXT: dir_index: 0

;--- input.ll
target triple = "arm64-apple-darwin"

%struct.S = type { i32 }

@s = global %struct.S zeroinitializer, align 4, !dbg !0

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!10, !11}

!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "s", scope: !2, file: !6, line: 1, type: !5, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !3, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !4)
!3 = !DIFile(filename: "/abs/a.cpp", directory: "/x")
!4 = !{!0}
!5 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "S", file: !6, line: 1, size: 32, elements: !7, identifier: "_ZTS1S")
!6 = !DIFile(filename: "/abs/a.cpp", directory: "")
!7 = !{!8}
!8 = !DIDerivedType(tag: DW_TAG_member, name: "x", scope: !5, file: !6, line: 1, baseType: !9, size: 32)
!9 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!10 = !{i32 7, !"Dwarf Version", i32 5}
!11 = !{i32 2, !"Debug Info Version", i32 3}

;--- input.map
---
triple: 'arm64-apple-darwin'
objects:
  - filename: input.o
    symbols:
      - { sym: _s, objAddr: 0x0, binAddr: 0x1000, size: 0x4 }
...
