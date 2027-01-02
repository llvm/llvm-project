; RUN: not llc -mtriple=bpfel -filetype=obj %s -o %t 2>&1 | FileCheck %s --implicit-check-not=error:
;
; Source code:
;   struct entry { typeof(nullptr) value; } nested;
;   typeof(nullptr) scalar;
; Compilation flag:
;   clang -target bpfel -std=c23 -O2 -g -S -emit-llvm globals.c
;
; The member and the variable share one unsupported type.
; CHECK: error: unsupported BTF type 'decltype(nullptr)'

@nested = global { ptr } zeroinitializer, !dbg !2
@scalar = global ptr null, !dbg !7

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!9}

!0 = distinct !DICompileUnit(language: DW_LANG_C11, file: !1, emissionKind: FullDebug, globals: !{!2, !7})
!1 = !DIFile(filename: "globals.c", directory: "/")
!2 = !DIGlobalVariableExpression(var: !3, expr: !DIExpression())
!3 = distinct !DIGlobalVariable(name: "nested", scope: !0, file: !1, line: 1, type: !4, isLocal: false, isDefinition: true)
!4 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "entry", size: 64, elements: !{!5})
!5 = !DIDerivedType(tag: DW_TAG_member, name: "value", scope: !4, baseType: !6, size: 64)
!6 = !DIBasicType(tag: DW_TAG_unspecified_type, name: "decltype(nullptr)")
!7 = !DIGlobalVariableExpression(var: !8, expr: !DIExpression())
!8 = distinct !DIGlobalVariable(name: "scalar", scope: !0, file: !1, line: 2, type: !6, isLocal: false, isDefinition: true)
!9 = !{i32 2, !"Debug Info Version", i32 3}
