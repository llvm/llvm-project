; RUN: split-file %s %t
; RUN: opt -disable-output -passes='print<dxil-signature>' %t/vertex.ll 2>&1 | FileCheck %s --check-prefix=VS-ANALYSIS
; RUN: opt -S -dxil-op-lower %t/vertex.ll | FileCheck %s --check-prefix=VS-DXIL
; RUN: opt -S -dxil-translate-metadata %t/vertex.ll | FileCheck %s --check-prefix=VS-MD
; RUN: opt -disable-output -passes='print<dxil-signature>' %t/pixel.ll 2>&1 | FileCheck %s --check-prefix=PS-ANALYSIS
; RUN: opt -S -dxil-op-lower %t/pixel.ll | FileCheck %s --check-prefix=PS-DXIL
; RUN: opt -S -dxil-translate-metadata %t/pixel.ll | FileCheck %s --check-prefix=PS-MD

; SV_CullDistance is a clip/cull element: it is written with storeOutput on
; vertex outputs and read with loadInput on pixel inputs, sharing at most two
; rows. Index 1 is a two-row float2 array and index 0 a float packed after it
; in the first row. The container parts are covered by
; ContainerData/SemanticSignatures-cull-distance.ll.

;--- vertex.ll
target triple = "dxil-pc-shadermodel6.0-vertex"

define void @main() #0 {
  %p = call float @llvm.dx.load.input.f32(i32 0, i32 0, i8 0, i32 poison)
  call void @llvm.dx.store.output.f32(i32 0, i32 0, i8 0, float %p)
  call void @llvm.dx.store.output.f32(i32 1, i32 0, i8 0, float 0.0)
  call void @llvm.dx.store.output.f32(i32 1, i32 0, i8 1, float 0.0)
  call void @llvm.dx.store.output.f32(i32 1, i32 1, i8 0, float 0.0)
  call void @llvm.dx.store.output.f32(i32 1, i32 1, i8 1, float 0.0)
  call void @llvm.dx.store.output.f32(i32 2, i32 0, i8 0, float 1.0)
  ret void
}
attributes #0 = { "hlsl.shader"="vertex" }

!dx.valver = !{!10}
!10 = !{i32 1, i32 8}
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!3}
!2 = !{!4, !5, !6}
!3 = !{i32 0, !"POSITION", i32 9, i32 0, !7, i32 0, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
!4 = !{i32 0, !"SV_Position", i32 9, i32 3, !7, i32 4, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 1, !"SV_CullDistance", i32 9, i32 7, !8, i32 2, i32 2, i8 2, i32 1, i8 0, i8 0, i8 0, i32 0}
!6 = !{i32 2, !"SV_CullDistance", i32 9, i32 7, !7, i32 2, i32 1, i8 1, i32 1, i8 2, i8 0, i8 0, i32 0}
!7 = !{i32 0}
!8 = !{i32 1, i32 2}

; VS-ANALYSIS:      Outputs: 3 elements, 3 vectors
; VS-ANALYSIS-NEXT: 0: SV_Position rows=1 cols=4 at 0:0 usage=1 dynamic=0
; VS-ANALYSIS-NEXT: 1: SV_CullDistance rows=2 cols=2 at 1:0 usage=3 dynamic=0
; VS-ANALYSIS-NEXT: 2: SV_CullDistance rows=1 cols=1 at 1:2 usage=4 dynamic=0

; VS-DXIL: call void @dx.op.storeOutput.f32(i32 5, i32 1, i32 0, i8 0, float 0.000000e+00)
; VS-DXIL: call void @dx.op.storeOutput.f32(i32 5, i32 1, i32 0, i8 1, float 0.000000e+00)
; VS-DXIL: call void @dx.op.storeOutput.f32(i32 5, i32 1, i32 1, i8 0, float 0.000000e+00)
; VS-DXIL: call void @dx.op.storeOutput.f32(i32 5, i32 1, i32 1, i8 1, float 0.000000e+00)
; VS-DXIL: call void @dx.op.storeOutput.f32(i32 5, i32 2, i32 0, i8 0, float 1.000000e+00)

; The operands are SigId, Name, CompType, SemanticKind, SemanticIndices,
; Interpolation, Rows, Cols, StartRow, StartCol and properties: float (9)
; CullDistance (7) elements with linear (2) interpolation.
; VS-MD-DAG: !{i32 1, !"SV_CullDistance", i8 9, i8 7, ![[#IDX12:]], i8 2, i32 2, i8 2, i32 1, i8 0, !{{[0-9]+}}}
; VS-MD-DAG: ![[#IDX12]] = !{i32 1, i32 2}
; VS-MD-DAG: !{i32 2, !"SV_CullDistance", i8 9, i8 7, !{{[0-9]+}}, i8 2, i32 1, i8 1, i32 1, i8 2, !{{[0-9]+}}}

;--- pixel.ll
target triple = "dxil-pc-shadermodel6.0-pixel"

define void @main() #0 {
  %c = call float @llvm.dx.load.input.f32(i32 1, i32 1, i8 1, i32 poison)
  call void @llvm.dx.store.output.f32(i32 0, i32 0, i8 0, float %c)
  ret void
}
attributes #0 = { "hlsl.shader"="pixel" }

!dx.valver = !{!10}
!10 = !{i32 1, i32 8}
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!3, !4}
!2 = !{!5}
!3 = !{i32 0, !"SV_Position", i32 9, i32 3, !7, i32 4, i32 1, i8 4, i32 0, i8 0, i8 0, i8 0, i32 0}
!4 = !{i32 1, !"SV_CullDistance", i32 9, i32 7, !8, i32 2, i32 2, i8 2, i32 1, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, !"SV_Target", i32 9, i32 16, !7, i32 0, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!7 = !{i32 0}
!8 = !{i32 1, i32 2}

; Only the second column of the array is read.
; PS-ANALYSIS:      Inputs: 2 elements, 3 vectors
; PS-ANALYSIS-NEXT: 0: SV_Position rows=1 cols=4 at 0:0 usage=0 dynamic=0
; PS-ANALYSIS-NEXT: 1: SV_CullDistance rows=2 cols=2 at 1:0 usage=2 dynamic=0

; PS-DXIL: call float @dx.op.loadInput.f32(i32 4, i32 1, i32 1, i8 1, i32 poison)

; PS-MD-DAG: !{i32 1, !"SV_CullDistance", i8 9, i8 7, !{{[0-9]+}}, i8 2, i32 2, i8 2, i32 1, i8 0, !{{[0-9]+}}}
