; RUN: llc -mtriple=x86_64-linux-gnu -filetype=obj %s -o %t 2>&1 | count 0
; RUN: llvm-objcopy --dump-section .BTF=- %t | %python %p/../../BPF/BTF/print_btf.py - | FileCheck %s --implicit-check-not="error:" --implicit-check-not="VAR 'nested'" --implicit-check-not="VAR 'scalar'" --implicit-check-not="STRUCT 'entry'"
;
; Source code:
;   struct entry { typeof(nullptr) value; } nested;
;   typeof(nullptr) scalar;
;   typeof(nullptr) *ptr;
;   struct entry *entry_ptr;
; Compilation flag:
;   clang -target x86_64-linux-gnu -std=c23 -O2 -gbtf -S -emit-llvm globals.c
;
; On non-BPF ELF targets, unrepresentable types such as decltype(nullptr) are
; skipped without backend errors rather than diagnosed. Globals whose value
; types are unrepresentable are omitted, while pointers to unrepresentable types
; fall back to void or a forward declaration.
; CHECK: {{\[}}[[PTR:[1-9][0-9]*]]] PTR '(anon)' type_id=0
; CHECK: VAR 'ptr' type_id=[[PTR]], linkage=global
; CHECK: {{\[}}[[ENTRY_PTR:[1-9][0-9]*]]] PTR '(anon)' type_id=[[FWD:[1-9][0-9]*]]
; CHECK: VAR 'entry_ptr' type_id=[[ENTRY_PTR]], linkage=global
; CHECK: {{\[}}[[FWD]]] FWD 'entry' fwd_kind=struct

@nested = global { ptr } zeroinitializer, !dbg !2
@scalar = global ptr null, !dbg !7
@ptr = global ptr null, !dbg !9
@entry_ptr = global ptr null, !dbg !12

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!15, !16}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug, globals: !{!2, !7, !9, !12})
!1 = !DIFile(filename: "globals.c", directory: "/")
!2 = !DIGlobalVariableExpression(var: !3, expr: !DIExpression())
!3 = distinct !DIGlobalVariable(name: "nested", scope: !0, file: !1, line: 1, type: !4, isLocal: false, isDefinition: true)
!4 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "entry", size: 64, elements: !{!5})
!5 = !DIDerivedType(tag: DW_TAG_member, name: "value", scope: !4, baseType: !6, size: 64)
!6 = !DIBasicType(tag: DW_TAG_unspecified_type, name: "decltype(nullptr)")
!7 = !DIGlobalVariableExpression(var: !8, expr: !DIExpression())
!8 = distinct !DIGlobalVariable(name: "scalar", scope: !0, file: !1, line: 2, type: !6, isLocal: false, isDefinition: true)
!9 = !DIGlobalVariableExpression(var: !10, expr: !DIExpression())
!10 = distinct !DIGlobalVariable(name: "ptr", scope: !0, file: !1, line: 3, type: !11, isLocal: false, isDefinition: true)
!11 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !6, size: 64)
!12 = !DIGlobalVariableExpression(var: !13, expr: !DIExpression())
!13 = distinct !DIGlobalVariable(name: "entry_ptr", scope: !0, file: !1, line: 4, type: !14, isLocal: false, isDefinition: true)
!14 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !4, size: 64)
!15 = !{i32 2, !"Debug Info Version", i32 3}
!16 = !{i32 7, !"BTF", i32 1}
