; RUN: llc -mtriple=bpfel -filetype=obj %s -o %t
; RUN: llvm-objcopy --dump-section .BTF=- %t | %python %p/print_btf.py - | FileCheck %s --check-prefix=PRUNE
; RUN: sed -e 's/!{!10, !11}/!{!10, !11, !99}/' -e '$a !99 = !{i32 8, !"BTF Prune", i32 0}' %s \
; RUN:   | llc -mtriple=bpfel -filetype=obj -o %t.noprune
; RUN: llvm-objcopy --dump-section .BTF=- %t.noprune | %python %p/print_btf.py - | FileCheck %s --check-prefix=NOPRUNE

; Default on BPF prunes pointer-only struct pointees to FWD; explicit
; -gno-prune-btf ("BTF Prune" = 0) emits the full pointee definition.
; PRUNE: STRUCT 'outer' size=8 vlen=1
; PRUNE: FWD 'inner' fwd_kind=struct
; NOPRUNE: STRUCT 'outer' size=8 vlen=1
; NOPRUNE: STRUCT 'inner' size=4 vlen=1

define void @f(ptr %o) !dbg !4 { ret void }

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!10, !11}
!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "prune.c", directory: "/")
!4 = distinct !DISubprogram(name: "f", scope: !1, file: !1, type: !5, unit: !0, spFlags: DISPFlagDefinition)
!5 = !DISubroutineType(types: !{null, !6})
!6 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !7, size: 64)
!7 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "outer", file: !1, size: 64, elements: !{!8})
!8 = !DIDerivedType(tag: DW_TAG_member, name: "p", scope: !7, baseType: !9, size: 64)
!9 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !12, size: 64)
!10 = !{i32 2, !"Debug Info Version", i32 3}
!11 = !{i32 2, !"Dwarf Version", i32 4}
!12 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "inner", file: !1, size: 32, elements: !{!13})
!13 = !DIDerivedType(tag: DW_TAG_member, name: "x", scope: !12, baseType: !14, size: 32)
!14 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
