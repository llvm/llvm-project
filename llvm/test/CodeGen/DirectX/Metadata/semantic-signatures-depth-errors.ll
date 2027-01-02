; RUN: split-file %s %t
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/type.ll 2>&1 | FileCheck %s --check-prefix=CHECK-TYPE
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/cols.ll 2>&1 | FileCheck %s --check-prefix=CHECK-COLS
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/index.ll 2>&1 | FileCheck %s --check-prefix=CHECK-INDEX
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/two.ll 2>&1 | FileCheck %s --check-prefix=CHECK-TWO
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/less.ll 2>&1 | FileCheck %s --check-prefix=CHECK-POSITION
; RUN: not opt -disable-output -passes=dxil-translate-metadata %t/greater.ll 2>&1 | FileCheck %s --check-prefix=CHECK-POSITION
; RUN: opt -disable-output -passes=dxil-translate-metadata %t/depth.ll
; RUN: opt -disable-output -passes=dxil-translate-metadata %t/centroid.ll
; RUN: opt -disable-output -passes=dxil-translate-metadata %t/sample.ll

; Each case is a complete module with SV_Depth, SV_DepthLessEqual or
; SV_DepthGreaterEqual outputs. The last three are valid.

;--- type.ll
; CHECK-TYPE: SV_Depth requires a scalar 16- or 32-bit floating-point value
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, null, !1}
!1 = !{!2}
!2 = !{i32 0, !"SV_Depth", i32 5, i32 17, !3, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!3 = !{i32 0}

;--- cols.ll
; Errors use the canonical semantic name.
; CHECK-COLS: SV_DepthLessEqual requires a scalar 16- or 32-bit floating-point value
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, null, !1}
!1 = !{!2}
!2 = !{i32 0, !"sv_depthlessequal", i32 9, i32 18, !3, i32 0, i32 1, i8 2, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!3 = !{i32 0}

;--- index.ll
; CHECK-INDEX: SV_DepthGreaterEqual requires semantic index 0
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, null, !1}
!1 = !{!2}
!2 = !{i32 0, !"SV_DepthGreaterEqual", i32 9, i32 19, !3, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!3 = !{i32 1}

;--- two.ll
; CHECK-TWO: pixel shaders allow only one depth output
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, null, !1}
!1 = !{!2, !4}
!2 = !{i32 0, !"SV_Depth", i32 9, i32 17, !3, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!4 = !{i32 1, !"SV_DepthLessEqual", i32 9, i32 18, !3, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!3 = !{i32 0}

;--- less.ll
; A conservative depth output requires the position to be interpolated at the
; centroid, unless the shader runs at sample frequency.
; CHECK-POSITION: SV_Position requires noperspective centroid or noperspective sample interpolation with SV_DepthGreaterEqual or SV_DepthLessEqual, unless the shader runs at sample frequency
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!4}
!2 = !{!5}
!4 = !{i32 0, !"SV_Position", i32 9, i32 3, !3, i32 4, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, !"SV_DepthLessEqual", i32 9, i32 18, !3, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!3 = !{i32 0}

;--- greater.ll
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!4}
!2 = !{!5}
!4 = !{i32 0, !"SV_Position", i32 9, i32 3, !3, i32 4, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, !"SV_DepthGreaterEqual", i32 9, i32 19, !3, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!3 = !{i32 0}

;--- depth.ll
; SV_Depth does not constrain the position interpolation.
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!4}
!2 = !{!5}
!4 = !{i32 0, !"SV_Position", i32 9, i32 3, !3, i32 4, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, !"SV_Depth", i32 9, i32 17, !3, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!3 = !{i32 0}

;--- centroid.ll
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!4}
!2 = !{!5}
!4 = !{i32 0, !"SV_Position", i32 9, i32 3, !3, i32 5, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, !"SV_DepthGreaterEqual", i32 8, i32 19, !3, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!3 = !{i32 0}

;--- sample.ll
target triple = "dxil-pc-shadermodel6.0-pixel"
define void @main() #0 { ret void }
attributes #0 = { "hlsl.shader"="pixel" }
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!4, !6}
!2 = !{!5}
!4 = !{i32 0, !"SV_Position", i32 9, i32 3, !3, i32 4, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
!6 = !{i32 1, !"A", i32 9, i32 0, !3, i32 6, i32 1, i8 1, i32 1, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, !"SV_DepthLessEqual", i32 9, i32 18, !3, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!3 = !{i32 0}
