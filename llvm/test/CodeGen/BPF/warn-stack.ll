; RUN: not llc -mtriple=bpfel < %s 2>&1 >/dev/null | FileCheck %s

;; A frame may use the whole 2048-byte default stack limit but not a byte more.
;;
;; Source:
;;   void doit(char *);
;;   void fit_2048(void)  { char buf[2048]; doit(buf); }
;;   void over_2048(void) { char buf[2049]; doit(buf); }

; CHECK-NOT: error:
; CHECK: error: warn_stack.c:3:3: in function over_2048 void (): Looks like the BPF stack limit is exceeded
; CHECK-NOT: error:

define void @fit_2048() !dbg !5 {
  %buf = alloca [2048 x i8], align 1
    #dbg_declare(ptr %buf, !9, !DIExpression(), !14)
  call void @doit(ptr %buf), !dbg !15
  ret void, !dbg !16
}

define void @over_2048() !dbg !17 {
  %buf = alloca [2049 x i8], align 1
    #dbg_declare(ptr %buf, !19, !DIExpression(), !23)
  call void @doit(ptr %buf), !dbg !24
  ret void, !dbg !25
}

declare void @doit(ptr)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !4}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, enums: !2)
!1 = !DIFile(filename: "warn_stack.c", directory: "/w")
!2 = !{}
!3 = !{i32 2, !"Dwarf Version", i32 5}
!4 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "fit_2048", scope: !1, file: !1, line: 2, type: !6, scopeLine: 2, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !8)
!6 = !DISubroutineType(types: !7)
!7 = !{null}
!8 = !{!9}
!9 = !DILocalVariable(name: "buf", scope: !5, file: !1, line: 2, type: !10)
!10 = !DICompositeType(tag: DW_TAG_array_type, baseType: !11, size: 16384, elements: !12)
!11 = !DIBasicType(name: "char", size: 8, encoding: DW_ATE_signed_char)
!12 = !{!13}
!13 = !DISubrange(count: 2048)
!14 = !DILocation(line: 2, column: 2, scope: !5)
!15 = !DILocation(line: 2, column: 3, scope: !5)
!16 = !DILocation(line: 2, column: 4, scope: !5)
!17 = distinct !DISubprogram(name: "over_2048", scope: !1, file: !1, line: 3, type: !6, scopeLine: 3, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !18)
!18 = !{!19}
!19 = !DILocalVariable(name: "buf", scope: !17, file: !1, line: 3, type: !20)
!20 = !DICompositeType(tag: DW_TAG_array_type, baseType: !11, size: 16392, elements: !21)
!21 = !{!22}
!22 = !DISubrange(count: 2049)
!23 = !DILocation(line: 3, column: 2, scope: !17)
!24 = !DILocation(line: 3, column: 3, scope: !17)
!25 = !DILocation(line: 3, column: 4, scope: !17)
