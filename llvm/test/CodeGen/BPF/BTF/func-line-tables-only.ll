; RUN: llc -mtriple=bpfel -filetype=obj -o %t1 %s
; RUN: llvm-objcopy --dump-section='.BTF'=%t2 %t1
; RUN: %python %p/print_btf.py %t2 | FileCheck %s

; With -gline-tables-only, the type arrays of subroutine types are empty,
; without even a return type. All functions, including the extern ext, get
; a prototype without return type and parameters. f3 has DW_CC_nocall,
; which is ignored without the types.
;
; Hand-written IR, similar to clang -target bpf -O2 -gline-tables-only for:
;   unsigned f1(unsigned a) { return a; }
;   void f2(char *p, unsigned long n, _Bool b) { *p = b; }
;   static __attribute__((noinline)) unsigned f3(void) { return 2; }
;   extern unsigned ext(unsigned);
;   unsigned f4(void) { return ext(1) + f3(); }

define dso_local i32 @f1(i32 %a) !dbg !5 {
  ret i32 %a, !dbg !8
}

define dso_local void @f2(ptr %p, i64 %n, i1 zeroext %b) !dbg !9 {
  %v = zext i1 %b to i8, !dbg !10
  store i8 %v, ptr %p, align 1, !dbg !10
  ret void, !dbg !10
}

define internal i32 @f3() noinline !dbg !11 {
  ret i32 2, !dbg !12
}

define dso_local i32 @f4() !dbg !13 {
  %r = call i32 @ext(i32 1), !dbg !14
  %s = call i32 @f3(), !dbg !14
  %t = add i32 %r, %s, !dbg !14
  ret i32 %t, !dbg !14
}

declare !dbg !15 i32 @ext(i32)

; CHECK:      [1] FUNC_PROTO '(anon)' ret_type_id=0 vlen=0
; CHECK-NEXT: [2] FUNC 'f1' type_id=1 linkage=global
; CHECK-NEXT: [3] FUNC_PROTO '(anon)' ret_type_id=0 vlen=0
; CHECK-NEXT: [4] FUNC 'f2' type_id=3 linkage=global
; CHECK-NEXT: [5] FUNC_PROTO '(anon)' ret_type_id=0 vlen=0
; CHECK-NEXT: [6] FUNC 'f3' type_id=5 linkage=static
; CHECK-NEXT: [7] FUNC_PROTO '(anon)' ret_type_id=0 vlen=0
; CHECK-NEXT: [8] FUNC 'f4' type_id=7 linkage=global
; CHECK-NEXT: [9] FUNC_PROTO '(anon)' ret_type_id=0 vlen=0
; CHECK-NEXT: [10] FUNC 'ext' type_id=9 linkage=extern
; CHECK-EMPTY:

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, producer: "clang", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, splitDebugInlining: false, nameTableKind: None)
!1 = !DIFile(filename: "t.c", directory: "/tmp")
!2 = !{i32 7, !"Dwarf Version", i32 5}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{}
!5 = distinct !DISubprogram(name: "f1", scope: !1, file: !1, line: 1, type: !6, scopeLine: 1, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!6 = !DISubroutineType(types: !4)
!7 = !DISubroutineType(cc: DW_CC_nocall, types: !4)
!8 = !DILocation(line: 1, column: 1, scope: !5)
!9 = distinct !DISubprogram(name: "f2", scope: !1, file: !1, line: 2, type: !6, scopeLine: 2, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!10 = !DILocation(line: 2, column: 1, scope: !9)
!11 = distinct !DISubprogram(name: "f3", scope: !1, file: !1, line: 3, type: !7, scopeLine: 3, spFlags: DISPFlagLocalToUnit | DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!12 = !DILocation(line: 3, column: 1, scope: !11)
!13 = distinct !DISubprogram(name: "f4", scope: !1, file: !1, line: 4, type: !6, scopeLine: 4, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !0)
!14 = !DILocation(line: 4, column: 1, scope: !13)
!15 = !DISubprogram(name: "ext", scope: !1, file: !1, line: 5, type: !6, spFlags: DISPFlagOptimized)
