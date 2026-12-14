; RUN: not llvm-as %s 2>&1 | FileCheck %s

; CHECK: error: expected string constant
; CHECK-NOT: PLEASE submit a bug report

!namednode = !{!0}
!0 = !DISubprogram(name: "f", linkageName: "f", scope: !1, type: !2, spFlags: 0)
!1 = !DICompositeType(tag: DW_TAG_structure_type, name: 12, elements: !3)
!2 = !DISubroutineType(types: !4)
!3 = !{!0}
!4 = !{null}
