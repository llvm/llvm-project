; RUN: llc -filetype=obj %s -o %t.dxbc
; RUN: obj2yaml %t.dxbc | FileCheck %s

; A vertex shader writing two SV_CullDistance elements that share a clip/cull
; row: index 1 is a two-row float2 array and index 0 a float packed after it.
; They are written to the OSG1 and PSV0 parts with the CullDistance system
; value. Analysis, lowering and metadata are covered by
; Metadata/semantic-signatures-cull-distance.ll.
target triple = "dxil-pc-shadermodel6.0-vertex"

define void @main() #0 {
  %p = call <4 x float> @llvm.dx.load.input.v4f32(i32 0, i32 0, i8 0, i32 poison)
  call void @llvm.dx.store.output.v4f32(i32 0, i32 0, i8 0, <4 x float> %p)
  call void @llvm.dx.store.output.v2f32(i32 1, i32 0, i8 0, <2 x float> zeroinitializer)
  call void @llvm.dx.store.output.v2f32(i32 1, i32 1, i8 0, <2 x float> zeroinitializer)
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

; Signature parameters are ordered by register, so the second row of index 1
; follows index 0.
; CHECK: Name: OSG1
; CHECK:      Name: SV_CullDistance
; CHECK-NEXT: Index: 1
; CHECK-NEXT: SystemValue: CullDistance
; CHECK-NEXT: CompType: Float32
; CHECK-NEXT: Register: 1
; CHECK-NEXT: Mask: 3
; CHECK:      Name: SV_CullDistance
; CHECK-NEXT: Index: 0
; CHECK-NEXT: SystemValue: CullDistance
; CHECK-NEXT: CompType: Float32
; CHECK-NEXT: Register: 1
; CHECK-NEXT: Mask: 4
; CHECK:      Name: SV_CullDistance
; CHECK-NEXT: Index: 2
; CHECK-NEXT: SystemValue: CullDistance
; CHECK-NEXT: CompType: Float32
; CHECK-NEXT: Register: 2
; CHECK-NEXT: Mask: 3
; CHECK: Name: PSV0
; CHECK:      SigOutputElements:
; CHECK:        - Name:
; CHECK:        - Name:
; CHECK-NEXT:     Indices: [ 1, 2 ]
; CHECK-NEXT:     StartRow: 1
; CHECK-NEXT:     Cols: 2
; CHECK-NEXT:     StartCol: 0
; CHECK-NEXT:     Allocated: true
; CHECK-NEXT:     Kind: CullDistance
; CHECK-NEXT:     ComponentType: Float32
; CHECK-NEXT:     Interpolation: Linear
