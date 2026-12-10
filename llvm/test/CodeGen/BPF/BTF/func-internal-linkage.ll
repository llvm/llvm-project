; RUN: llc -mtriple=bpfel -filetype=obj -o %t1 %s
; RUN: llvm-objcopy --dump-section='.BTF'=%t2 %t1
; RUN: %python %p/print_btf.py %t2 | FileCheck %s

; A function whose DISubprogram is not local to its unit, but which has
; internal linkage, e.g. because bpf-linker internalized it, gets static
; BTF linkage. Its ELF symbol is local, so libbpf and the verifier must
; not treat it as a global function.
;
; Source code:
;   __attribute__((noinline)) int foo(int a) { return a + 1; }
;   int bar(int a) { return foo(a); }
; Compilation flag:
;   clang -target bpf -O2 -g -S -emit-llvm t.c
; and then foo was changed to internal linkage.

define internal i32 @foo(i32 noundef %a) local_unnamed_addr #0 !dbg !7 {
entry:
    #dbg_value(i32 %a, !12, !DIExpression(), !13)
  %add = add nsw i32 %a, 1, !dbg !14
  ret i32 %add, !dbg !15
}

define dso_local i32 @bar(i32 noundef %a) local_unnamed_addr !dbg !16 {
entry:
    #dbg_value(i32 %a, !18, !DIExpression(), !19)
  %call = tail call i32 @foo(i32 noundef %a), !dbg !20
  ret i32 %call, !dbg !21
}

attributes #0 = { noinline }

; CHECK:      [1] INT 'int' size=4 bits_offset=0 nr_bits=32 encoding=SIGNED
; CHECK-NEXT: [2] FUNC_PROTO '(anon)' ret_type_id=1 vlen=1
; CHECK-NEXT: 	'a' type_id=1
; CHECK-NEXT: [3] FUNC 'foo' type_id=2 linkage=static
; CHECK-NEXT: [4] FUNC_PROTO '(anon)' ret_type_id=1 vlen=1
; CHECK-NEXT: 	'a' type_id=1
; CHECK-NEXT: [5] FUNC 'bar' type_id=4 linkage=global

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "t.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!7 = distinct !DISubprogram(name: "foo", scope: !1, file: !1, line: 1, type: !8, scopeLine: 1, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !11)
!8 = !DISubroutineType(types: !9)
!9 = !{!10, !10}
!10 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!11 = !{!12}
!12 = !DILocalVariable(name: "a", arg: 1, scope: !7, file: !1, line: 1, type: !10)
!13 = !DILocation(line: 0, scope: !7)
!14 = !DILocation(line: 1, column: 53, scope: !7)
!15 = !DILocation(line: 1, column: 44, scope: !7)
!16 = distinct !DISubprogram(name: "bar", scope: !1, file: !1, line: 2, type: !8, scopeLine: 2, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0, retainedNodes: !17)
!17 = !{!18}
!18 = !DILocalVariable(name: "a", arg: 1, scope: !16, file: !1, line: 2, type: !10)
!19 = !DILocation(line: 0, scope: !16)
!20 = !DILocation(line: 2, column: 25, scope: !16)
!21 = !DILocation(line: 2, column: 18, scope: !16)
