; The linkage name of a function that is not external is unique within its
; unit only. Two units give the same name to their own init(), and to the
; templates instantiated over the lambda in it. Such functions must stay apart,
; unless they are declared at the same place over the same types, like twice().
;
; common.h:
;   template <class T> struct Box {
;     template <class F> int apply(F f) { return f(); }
;   };
;   template <class F> inline int call(F f) { return f(); }
;   static inline int twice(int x) { return 2 * x; }
; a.cpp, and b.cpp with b() for a():
;   static int init() { auto l = [] { return 1; }; return Box<int>().apply(l) + call(l); }
;   int a() { return twice(init()); }

; RUN: rm -rf %t && split-file %s %t
; RUN: sed -e 's/a\.cpp/b.cpp/g' -e 's/_Z1av/_Z1bv/g' -e 's/name: "a"/name: "b"/' %t/a.ll > %t/b.ll
; RUN: %llc_dwarf -mtriple=arm64-apple-darwin -filetype=obj %t/a.ll -o %t/a.o
; RUN: %llc_dwarf -mtriple=arm64-apple-darwin -filetype=obj %t/b.ll -o %t/b.o

; RUN: dsymutil -f --linker=classic -oso-prepend-path=%t -y %t/input.map -o %t/classic.dwarf
; RUN: llvm-dwarfdump --verify %t/classic.dwarf

; RUN: dsymutil -f --linker=parallel -oso-prepend-path=%t -y %t/input.map -o %t/parallel.dwarf
; RUN: llvm-dwarfdump --verify %t/parallel.dwarf
; RUN: llvm-dwarfdump --debug-info %t/parallel.dwarf | FileCheck %s \
; RUN:   --implicit-check-not='DW_AT_name ("twice")'

; CHECK: DW_AT_name ("__artificial_type_unit")

; CHECK: DW_TAG_structure_type
; CHECK: DW_AT_name ("Box<int>")
; CHECK: DW_TAG_subprogram
; CHECK: DW_AT_name ("apply<(lambda at a.cpp:2:45)>")
; CHECK: DW_TAG_subprogram
; CHECK: DW_AT_name ("apply<(lambda at b.cpp:2:45)>")

; CHECK: DW_AT_name ("call<(lambda at a.cpp:2:45)>")
; CHECK: DW_AT_name ("call<(lambda at b.cpp:2:45)>")

; CHECK: DW_AT_name ("init")
; CHECK: DW_AT_decl_file ("/tu{{[/\\]}}a.cpp")
; CHECK: DW_AT_name ("init")
; CHECK: DW_AT_decl_file ("/tu{{[/\\]}}b.cpp")

; CHECK: DW_AT_name ("twice")

; A function that is external is the same function in every unit, whatever
; name a unit has for it.
; FIXME: The parallel linker indexes it under the name each unit has for it.
; RUN: sed 's/DISPFlagLocalToUnit | //' %t/a.ll > %t/a-external.ll
; RUN: sed 's/DISPFlagLocalToUnit | //' %t/b.ll > %t/b-external.ll
; RUN: %llc_dwarf -mtriple=arm64-apple-darwin -filetype=obj %t/a-external.ll -o %t/a.o
; RUN: %llc_dwarf -mtriple=arm64-apple-darwin -filetype=obj %t/b-external.ll -o %t/b.o
; RUN: dsymutil -f --linker=parallel --verify-dwarf=none -oso-prepend-path=%t -y %t/input.map -o %t/external.dwarf
; RUN: not llvm-dwarfdump --verify %t/external.dwarf | FileCheck %s --check-prefix=EXTERNAL

; EXTERNAL: error: Name Index {{.*}} mismatched Name of DIE

;--- a.ll
target triple = "arm64-apple-darwin"

define i32 @_Z1av() !dbg !12 {
  %x = call i32 @"_ZN3BoxIiE5applyIZL4initvE3$_0EEiT_"(), !dbg !22
  %y = add i32 %x, 1, !dbg !24
  %z = shl i32 %y, 1, !dbg !26
  ret i32 %z, !dbg !27
}

define internal i32 @"_ZN3BoxIiE5applyIZL4initvE3$_0EEiT_"() !dbg !28 {
  ret i32 1, !dbg !30
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "a.cpp", directory: "/tu")
!2 = !DIFile(filename: "common.h", directory: "/tu")
!3 = !{i32 7, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!6 = !DISubroutineType(types: !7)
!7 = !{!5}
!8 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Box<int>", file: !2, line: 1, size: 8, elements: !9, templateParams: !10, identifier: "_ZTS3BoxIiE")
!9 = !{}
!10 = !{!11}
!11 = !DITemplateTypeParameter(name: "T", type: !5)
!12 = distinct !DISubprogram(name: "a", linkageName: "_Z1av", scope: !1, file: !1, line: 3, type: !6, scopeLine: 3, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!13 = distinct !DISubprogram(name: "init", linkageName: "_ZL4initv", scope: !1, file: !1, line: 2, type: !6, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!14 = distinct !DICompositeType(tag: DW_TAG_class_type, scope: !13, file: !1, line: 2, size: 8, elements: !9)
!15 = distinct !DISubprogram(name: "call<(lambda at a.cpp:2:45)>", linkageName: "_Z4callIZL4initvE3$_0EiT_", scope: !2, file: !2, line: 4, type: !16, scopeLine: 4, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, templateParams: !18)
!16 = !DISubroutineType(types: !17)
!17 = !{!5, !14}
!18 = !{!19}
!19 = !DITemplateTypeParameter(name: "F", type: !14)
!20 = distinct !DISubprogram(name: "twice", linkageName: "_ZL5twicei", scope: !2, file: !2, line: 5, type: !6, scopeLine: 5, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!21 = distinct !DILocation(line: 3, column: 24, scope: !12)
!22 = !DILocation(line: 2, column: 55, scope: !13, inlinedAt: !21)
!23 = distinct !DILocation(line: 2, column: 85, scope: !13, inlinedAt: !21)
!24 = !DILocation(line: 4, column: 43, scope: !15, inlinedAt: !23)
!25 = distinct !DILocation(line: 3, column: 18, scope: !12)
!26 = !DILocation(line: 5, column: 41, scope: !20, inlinedAt: !25)
!27 = !DILocation(line: 3, column: 11, scope: !12)
!28 = distinct !DISubprogram(name: "apply<(lambda at a.cpp:2:45)>", linkageName: "_ZN3BoxIiE5applyIZL4initvE3$_0EEiT_", scope: !8, file: !2, line: 2, type: !16, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0, templateParams: !18, declaration: !29)
!29 = !DISubprogram(name: "apply<(lambda at a.cpp:2:45)>", linkageName: "_ZN3BoxIiE5applyIZL4initvE3$_0EEiT_", scope: !8, file: !2, line: 2, type: !16, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagLocalToUnit | DISPFlagOptimized, templateParams: !18)
!30 = !DILocation(line: 2, column: 44, scope: !28)

;--- input.map
---
triple: 'arm64-apple-darwin'
objects:
  - filename: a.o
    symbols:
      - { sym: __Z1av, objAddr: 0x0, binAddr: 0x1000, size: 0x18 }
      - { sym: '__ZN3BoxIiE5applyIZL4initvE3$_0EEiT_', objAddr: 0x18, binAddr: 0x1018, size: 0x8 }
  - filename: b.o
    symbols:
      - { sym: __Z1bv, objAddr: 0x0, binAddr: 0x2000, size: 0x18 }
      - { sym: '__ZN3BoxIiE5applyIZL4initvE3$_0EEiT_', objAddr: 0x18, binAddr: 0x2018, size: 0x8 }
...
