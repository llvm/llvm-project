; RUN: llc -mtriple=x86_64-linux-gnu -filetype=obj %s -o %t
; RUN: llvm-objcopy --dump-section .BTF=- %t | %python %p/../../BPF/BTF/print_btf.py - | FileCheck %s

; A qualified void return is representable. Keep its type chain, not just
; the unqualified void type ID.
; CHECK: [[PROTO:[0-9]+]]] FUNC_PROTO '(anon)' ret_type_id=[[QUAL:[1-9][0-9]*]] vlen=0
; CHECK: {{\[}}[[QUAL]]] CONST '(anon)' type_id=[[ALIAS:[1-9][0-9]*]]
; CHECK: {{\[}}[[ALIAS]]] TYPEDEF 'alias' type_id=0
; CHECK: FUNC 'f' type_id=[[PROTO]] linkage=global

define void @f() !dbg !4 { ret void }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2, !3}
!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "alias.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 7, !"BTF", i32 1}
!4 = distinct !DISubprogram(name: "f", scope: !1, file: !1, type: !5, unit: !0, spFlags: DISPFlagDefinition)
!5 = !DISubroutineType(types: !{!6})
!6 = !DIDerivedType(tag: DW_TAG_const_type, baseType: !7)
!7 = !DIDerivedType(tag: DW_TAG_typedef, name: "alias", file: !1, baseType: null)
