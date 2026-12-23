; RUN: llc -mtriple=x86_64-linux-gnu -filetype=obj %s -o %t
; RUN: llvm-objcopy --dump-section .BTF=- %t | %python %p/../../BPF/BTF/print_btf.py - | FileCheck %s
; A pointer to an unsupported member pointer stays opaque, even when the
; member pointer's own base is a named record eligible for a deferred fixup.
; A type tag must wrap the same forward declaration as an ordinary pointer.
; CHECK: STRUCT 'holder' size=16 vlen=2
; CHECK-NEXT: 'p' type_id=[[PTR:[0-9]+]] bits_offset=0
; CHECK-NEXT: 'pp' type_id=[[PP:[0-9]+]] bits_offset=64
; CHECK: {{\[}}[[PTR]]] PTR '(anon)' type_id=[[FWD:[0-9]+]]
; CHECK: {{\[}}[[PP]]] PTR '(anon)' type_id=0
; CHECK: {{\[}}[[TAGGED:[0-9]+]]] PTR '(anon)' type_id=[[TAG:[0-9]+]]
; CHECK: VAR 'tagged' type_id=[[TAGGED]],
; CHECK: {{\[}}[[FWD]]] FWD 'payload' fwd_kind=struct
; CHECK: {{\[}}[[TAG]]] TYPE_TAG 'tag1' type_id=[[FWD]]

@h = global { ptr, ptr } zeroinitializer, !dbg !0
@tagged = global ptr null, !dbg !15
!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!3, !4}
!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "h", scope: !2, type: !5, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !6, emissionKind: FullDebug, globals: !{!0, !15})
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = !{i32 7, !"BTF", i32 1}
!5 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "holder", size: 128, elements: !{!7, !12})
!6 = !DIFile(filename: "test.cpp", directory: "/")
!7 = !DIDerivedType(tag: DW_TAG_member, name: "p", scope: !5, baseType: !8, size: 64)
!8 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !9, size: 64)
!9 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "payload", size: 256, elements: !{!10})
!10 = !DIDerivedType(tag: DW_TAG_member, name: "value", scope: !9, baseType: !11, size: 256)
!11 = !DIBasicType(name: "complex", size: 256, encoding: DW_ATE_complex_float)
!12 = !DIDerivedType(tag: DW_TAG_member, name: "pp", scope: !5, baseType: !13, size: 64, offset: 64)
!13 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !14, size: 64)
!14 = !DIDerivedType(tag: DW_TAG_ptr_to_member_type, baseType: !9, size: 64, extraData: !5)
!15 = !DIGlobalVariableExpression(var: !16, expr: !DIExpression())
!16 = distinct !DIGlobalVariable(name: "tagged", scope: !2, type: !17, isLocal: false, isDefinition: true)
!17 = !DIDerivedType(tag: DW_TAG_pointer_type, baseType: !9, size: 64, annotations: !18)
!18 = !{!19}
!19 = !{!"btf_type_tag", !"tag1"}
