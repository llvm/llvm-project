; RUN: split-file %s %t
; RUN: cat %t/base.ll %t/default.ll | llc -mtriple=x86_64-linux-gnu -filetype=obj -o %t.default
; RUN: llvm-objcopy --dump-section .BTF=- %t.default | %python %p/../../BPF/BTF/print_btf.py - | FileCheck %s --check-prefix=NOPRUNE
; RUN: cat %t/base.ll %t/pruned.ll | llc -mtriple=x86_64-linux-gnu -filetype=obj -o %t.pruned
; RUN: llvm-objcopy --dump-section .BTF=- %t.pruned | %python %p/../../BPF/BTF/print_btf.py - | FileCheck %s --check-prefix=PRUNE

; Deferred pointees are emitted in first-use order, not by metadata address:
; as full STRUCTs by default (-gno-prune-btf) and as FWDs under -gprune-btf.
; NOPRUNE: STRUCT 'berry' size=4 vlen=0
; NOPRUNE-NEXT: {{.*}} STRUCT 'apple' size=4 vlen=0
; PRUNE: FWD 'berry'
; PRUNE-NEXT: {{.*}} FWD 'apple'

;--- base.ll
define void @f(ptr %l) !dbg !4 { ret void }

!llvm.dbg.cu = !{!0}
!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "order.c", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!3 = !{i32 7, !"BTF", i32 1}
!4 = distinct !DISubprogram(name: "f", scope: !1, file: !1, type: !DISubroutineType(types: !{null, !12}), unit: !0, spFlags: DISPFlagDefinition, retainedNodes: !{!5})
!12 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !5, size: 64)
!5 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "local", scope: !4, size: 128, elements: !{!6, !7})
!6 = !DIDerivedType(tag: DW_TAG_member, name: "pa", scope: !5, baseType: !8, size: 64, offset: 64)
!7 = !DIDerivedType(tag: DW_TAG_member, name: "pb", scope: !5, baseType: !9, size: 64)
!8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !10, size: 64)
!9 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !11, size: 64)
!10 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "apple", file: !1, size: 32)
!11 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "berry", file: !1, size: 32)

;--- default.ll
!llvm.module.flags = !{!2, !3}

;--- pruned.ll
!llvm.module.flags = !{!2, !3, !99}
!99 = !{i32 8, !"BTF Prune", i32 1}
