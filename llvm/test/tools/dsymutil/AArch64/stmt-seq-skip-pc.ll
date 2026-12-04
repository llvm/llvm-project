; A subprogram that is not in the debug map loses DW_AT_low_pc and
; DW_AT_high_pc. It must also lose DW_AT_LLVM_stmt_sequence: the linked line
; table has no sequence for a function that was not linked. Before the fix,
; dsymutil set the attribute to 0xffffffff, and the verifier rejected it.
;
; a.cpp:
;   template <class F> __attribute__((noinline)) int call(F f) { return f(); }
;   int stripped(int x) { return call([x] { return x + 1; }); }
;
; The debug map has only call<>, as if the linker dead-stripped stripped().
; dsymutil keeps the DIE of stripped() all the same: it is the parent of the
; closure type, and call<> uses the closure type as its template argument.

; RUN: rm -rf %t && split-file %s %t
; RUN: %llc_dwarf -mtriple=arm64-apple-darwin -filetype=obj \
; RUN:   -emit-func-debug-line-table-offsets %t/input.ll -o %t/input.o

; RUN: dsymutil -f --linker=classic -oso-prepend-path=%t -y %t/input.map -o %t/classic.dwarf
; RUN: llvm-dwarfdump --verify %t/classic.dwarf
; RUN: llvm-dwarfdump --debug-info %t/classic.dwarf | FileCheck %s

; With ODR uniquing, the parallel linker moves the DIE of stripped() to the
; artificial type unit, which has no DW_AT_LLVM_stmt_sequence. Disable it to
; keep the DIE in the compile unit.
; RUN: dsymutil -f --linker=parallel --no-odr -oso-prepend-path=%t -y %t/input.map -o %t/parallel.dwarf
; RUN: llvm-dwarfdump --verify %t/parallel.dwarf
; RUN: llvm-dwarfdump --debug-info %t/parallel.dwarf | FileCheck %s

; CHECK:      DW_TAG_subprogram
; CHECK-NOT:  DW_TAG
; CHECK-NOT:  DW_AT_low_pc
; CHECK-NOT:  DW_AT_LLVM_stmt_sequence
; CHECK:      DW_AT_name ("stripped")

; CHECK:      DW_TAG_subprogram
; CHECK-NEXT:   DW_AT_low_pc (0x0000000000001000)
; CHECK-NEXT:   DW_AT_high_pc (0x0000000000001008)
; CHECK-NOT:  DW_TAG
; CHECK:        DW_AT_LLVM_stmt_sequence (0x{{[0-9a-f]+}})
; CHECK-NOT:  DW_TAG
; CHECK:        DW_AT_name ("call<(lambda at a.cpp:2:35)>")

;--- input.ll
target triple = "arm64-apple-darwin"

define i32 @_Z8strippedi(i32 %x) !dbg !7 {
  %r = tail call i32 @"_Z4callIZ8strippediE3$_0EiT_"(i32 %x), !dbg !8
  ret i32 %r, !dbg !8
}

define internal i32 @"_Z4callIZ8strippediE3$_0EiT_"(i32 %f) noinline !dbg !11 {
  %r = add i32 %f, 1, !dbg !16
  ret i32 %r, !dbg !16
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "a.cpp", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 4}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!5 = !DISubroutineType(types: !6)
!6 = !{!4, !4}
!7 = distinct !DISubprogram(name: "stripped", linkageName: "_Z8strippedi", scope: !1, file: !1, line: 2, type: !5, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!8 = !DILocation(line: 2, column: 30, scope: !7)
!9 = distinct !DICompositeType(tag: DW_TAG_class_type, scope: !7, file: !1, line: 2, size: 32, elements: !10)
!10 = !{}
!11 = distinct !DISubprogram(name: "call<(lambda at a.cpp:2:35)>", linkageName: "_Z4callIZ8strippediE3$_0EiT_", scope: !1, file: !1, line: 1, type: !12, scopeLine: 1, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, templateParams: !14)
!12 = !DISubroutineType(types: !13)
!13 = !{!4, !9}
!14 = !{!15}
!15 = !DITemplateTypeParameter(name: "F", type: !9)
!16 = !DILocation(line: 1, column: 70, scope: !11)

;--- input.map
# stripped() is not in the debug map.
---
triple: 'arm64-apple-darwin'
objects:
  - filename: input.o
    symbols:
      - { sym: '__Z4callIZ8strippediE3$_0EiT_', objAddr: 0x4, binAddr: 0x1000, size: 0x8 }
...
