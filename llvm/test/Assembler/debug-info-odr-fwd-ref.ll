; RUN: llvm-as %s -o %t.bc

; RUN: llvm-dis %t.bc -o - | FileCheck %s
; RUN: llvm-bcanalyzer %t.bc --dump | FileCheck %s --check-prefix=ORDER

;; Check the debug-info ODR uniquing infrastructure can handle a fwd ref
;; (scope !1) in bitcode.

;; bcanalyzer output to confirm subprogram comes first.
; ORDER: <METADATA_BLOCK
; ORDER:   <SUBPROGRAM
; ORDER:   <COMPOSITE_TYPE
; ORDER: </METADATA_BLOCK>

; CHECK: !named = !{!0}
; CHECK-EMPTY:
; CHECK-NEXT: !0 = !DICompositeType(tag: DW_TAG_structure_type, name: "C", elements: !1)
; CHECK-NEXT: !1 = !{!2}
; CHECK-NEXT: !2 = !DISubprogram(name: "f", linkageName: "f", scope: !0, type: !3, spFlags: 0)
; CHECK-NEXT: !3 = !DISubroutineType(types: !4)
; CHECK-NEXT: !4 = !{null}

!named = !{!1}
!0 = !DISubprogram(name: "f", linkageName: "f", scope: !1, type: !2, spFlags: 0)
!1 = !DICompositeType(tag: DW_TAG_structure_type, name: "C", elements: !3)
!2 = !DISubroutineType(types: !4)
!3 = !{!0}
!4 = !{null}
