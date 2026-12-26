; RUN: llc -mtriple=bpfel -filetype=obj %s -o %t
; RUN: llvm-objcopy --dump-section .BTF=- %t | %python %p/print_btf.py - | FileCheck %s
;
; libbpf needs the VAR and DATASEC even for an untyped kernel symbol:
;   extern const void sym __attribute__((section(".ksyms")));
;   const void *ptr = &sym;
;   extern void bare __attribute__((section(".ksyms")));
;   void *other = &bare;
;
; CHECK: [[CONST:[0-9]+]]] CONST '(anon)' type_id=0
; CHECK: [[VAR:[0-9]+]]] VAR 'sym' type_id=[[CONST]], linkage=extern
; CHECK: [[BARE:[0-9]+]]] VAR 'bare' type_id=0, linkage=extern
; CHECK: DATASEC '.ksyms' size=0 vlen=2
; CHECK-NEXT: type_id=[[VAR]] offset=0 size=1
; CHECK-NEXT: type_id=[[BARE]] offset=0 size=1

@sym = external constant i8, section ".ksyms", !dbg !0
@ptr = global ptr @sym
@bare = external global i8, section ".ksyms", !dbg !6
@other = global ptr @bare

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!5}
!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "sym", scope: !2, file: !3, line: 1, type: !4, isLocal: false, isDefinition: false)
!2 = distinct !DICompileUnit(language: DW_LANG_C11, file: !3, emissionKind: FullDebug, globals: !{!0, !6})
!3 = !DIFile(filename: "extern.c", directory: "/")
!4 = !DIDerivedType(tag: DW_TAG_const_type, baseType: null)
!5 = !{i32 2, !"Debug Info Version", i32 3}
!6 = !DIGlobalVariableExpression(var: !7, expr: !DIExpression())
!7 = distinct !DIGlobalVariable(name: "bare", scope: !2, file: !3, line: 3, isLocal: false, isDefinition: false)
