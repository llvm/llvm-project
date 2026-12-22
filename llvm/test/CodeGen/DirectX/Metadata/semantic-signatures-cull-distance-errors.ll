; RUN: split-file %s %t
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/int.ll 2>&1 | FileCheck %s --check-prefix=CHECK-INT
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/rows.ll 2>&1 | FileCheck %s --check-prefix=CHECK-ROWS
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/components.ll 2>&1 | FileCheck %s --check-prefix=CHECK-COMPONENTS
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/kind.ll 2>&1 | FileCheck %s --check-prefix=CHECK-KIND
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/output.ll 2>&1 | FileCheck %s --check-prefix=CHECK-OUTPUT

; Each case is a complete module with an invalid SV_CullDistance declaration.

;--- int.ll
; CHECK-INT: SV_CullDistance requires 16- or 32-bit floating-point components
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, null}
!1 = !{!2}
!2 = !{i32 0, !"SV_CullDistance", i32 5, i32 7, !3, i32 1, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!3 = !{i32 0}

;--- rows.ll
; Clip and cull distances share at most two rows.
; CHECK-ROWS: clip and cull distances must not use more than two rows (element 1)
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, null}
!1 = !{!2, !3}
!2 = !{i32 0, !"SV_CullDistance", i32 9, i32 7, !4, i32 2, i32 2, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!3 = !{i32 1, !"SV_CullDistance", i32 9, i32 7, !5, i32 2, i32 1, i8 1, i32 2, i8 0, i8 0, i8 0, i32 0}
!4 = !{i32 0, i32 1}
!5 = !{i32 2}

;--- components.ll
; Clip and cull distances share at most eight components.
; CHECK-COMPONENTS: clip and cull distances must not use more than eight components (element 2)
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, null}
!1 = !{!2, !3, !4}
!2 = !{i32 0, !"SV_CullDistance", i32 9, i32 7, !5, i32 2, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
!3 = !{i32 1, !"SV_CullDistance", i32 9, i32 7, !6, i32 2, i32 1, i8 4, i32 1, i8 0, i8 0, i8 0, i32 0}
!4 = !{i32 2, !"SV_CullDistance", i32 9, i32 7, !7, i32 2, i32 1, i8 1, i32 1, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0}
!6 = !{i32 1}
!7 = !{i32 2}

;--- kind.ll
; A vertex input with this name is an arbitrary semantic.
; CHECK-KIND: semantic name and kind disagree at this signature point
target triple = "dxil-pc-shadermodel6.0-vertex"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="vertex" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, null}
!1 = !{!2}
!2 = !{i32 0, !"SV_CullDistance", i32 9, i32 7, !3, i32 0, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!3 = !{i32 0}

;--- output.ll
; CHECK-OUTPUT: invalid or unsupported semantic for this stage and signature category
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, null, !1}
!1 = !{!2}
!2 = !{i32 0, !"SV_CullDistance", i32 9, i32 7, !3, i32 2, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!3 = !{i32 0}
