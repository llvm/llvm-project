; Pointers to members of different classes are different types, even when the
; member type is the same.
;
;   struct A {};
;   struct B {};
;   int A::*pa;
;   int B::*pb;

; RUN: rm -rf %t && split-file %s %t
; RUN: %llc_dwarf -mtriple=arm64-apple-darwin -filetype=obj %t/a.ll -o %t/a.o

; RUN: dsymutil --linker=classic -oso-prepend-path=%t -y %t/debug.map -f \
; RUN:   -o %t/classic.dwarf
; RUN: llvm-dwarfdump --verify %t/classic.dwarf
; RUN: llvm-dwarfdump --debug-info %t/classic.dwarf | FileCheck %s

; RUN: dsymutil --linker=parallel -oso-prepend-path=%t -y %t/debug.map -f \
; RUN:   -o %t/parallel.dwarf
; RUN: llvm-dwarfdump --verify %t/parallel.dwarf
; RUN: llvm-dwarfdump --debug-info %t/parallel.dwarf | FileCheck %s

; CHECK:      DW_AT_name{{.*}}"pa"
; CHECK-NEXT: DW_AT_type{{.*}}"int A::*"
; CHECK:      DW_AT_name{{.*}}"pb"
; CHECK-NEXT: DW_AT_type{{.*}}"int B::*"

;--- debug.map
---
triple:          'arm64-apple-darwin'
objects:
  - filename: a.o
    symbols:
      - { sym: _pa, objAddr: 0x0, binAddr: 0x10000, size: 0x8 }
      - { sym: _pb, objAddr: 0x8, binAddr: 0x10008, size: 0x8 }
...

;--- a.ll
target triple = "arm64-apple-darwin"

@pa = global i64 -1, !dbg !0
@pb = global i64 -1, !dbg !9

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!13, !14}

!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "pa", scope: !2, file: !3, line: 3, type: !5, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !3, emissionKind: FullDebug, globals: !4, nameTableKind: None)
!3 = !DIFile(filename: "a.cpp", directory: "/ptm")
!4 = !{!0, !9}
!5 = !DIDerivedType(tag: DW_TAG_ptr_to_member_type, baseType: !6, size: 64, extraData: !7)
!6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!7 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "A", file: !3, line: 1, size: 8, flags: DIFlagTypePassByValue, elements: !8, identifier: "_ZTS1A")
!8 = !{}
!9 = !DIGlobalVariableExpression(var: !10, expr: !DIExpression())
!10 = distinct !DIGlobalVariable(name: "pb", scope: !2, file: !3, line: 4, type: !11, isLocal: false, isDefinition: true)
!11 = !DIDerivedType(tag: DW_TAG_ptr_to_member_type, baseType: !6, size: 64, extraData: !12)
!12 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "B", file: !3, line: 2, size: 8, flags: DIFlagTypePassByValue, elements: !8, identifier: "_ZTS1B")
!13 = !{i32 7, !"Dwarf Version", i32 5}
!14 = !{i32 2, !"Debug Info Version", i32 3}
