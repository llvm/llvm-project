; RUN: not opt -S < %s 2>&1 | FileCheck %s --implicit-check-not="DICompositeType contains an element"

!named = !{!0, !7, !10, !13, !17, !19}

; CHECK: DICompositeType contains an element that is in scope of another type
!0 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "t1", elements: !1)
!1 = !{!3, !6}
!2 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!3 = !DIDerivedType(tag: DW_TAG_member, name: "right", scope: !0, baseType: !2)
!4 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "t2", elements: !5)
!5 = !{}
!6 = !DIDerivedType(tag: DW_TAG_member, name: "wrong_scope", scope: !4, baseType: !2)

; null scope may be ok.
!7 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "t3", elements: !8)
!8 = !{!9}
!9 = !DIDerivedType(tag: DW_TAG_member, name: "null_scope", baseType: !2)

; "element is in scope of another type" should not be triggered for incorrect scopes.
!10 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "t4", elements: !11)
!11 = !{!12}
!12 = !DIDerivedType(tag: DW_TAG_member, name: "weird_scope", scope: !11, baseType: !2)

; CHECK: DICompositeType contains an element that is in scope of another type
!13 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "t5", elements: !14)
!14 = !{!15}
!15 = !DISubprogram(name: "fn", scope: !4, type: !16, flags: DIFlagPrototyped, spFlags: DISPFlagPureVirtual | DISPFlagLocalToUnit)
!16 = !DISubroutineType(types: !5)

; CHECK: DICompositeType contains an element that is in scope of another type
!17 = distinct !DICompositeType(tag: DW_TAG_class_type, name: "t6", elements: !18)
!18 = !{!15}

; CHECK: DICompositeType contains an element that is in scope of another type
!19 = distinct !DICompositeType(tag: DW_TAG_union_type, name: "t7", elements: !20)
!20 = !{!6}
