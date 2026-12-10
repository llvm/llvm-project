; RUN: split-file %s %t
; RUN: llc -filetype=obj %t/depth.ll -o %t/depth.dxbc
; RUN: obj2yaml %t/depth.dxbc | FileCheck %s -DSEM=SV_Depth -DSV=Depth -DKIND=Depth
; RUN: llc -filetype=obj %t/less.ll -o %t/less.dxbc
; RUN: obj2yaml %t/less.dxbc | FileCheck %s -DSEM=SV_DepthLessEqual -DSV=DepthLE -DKIND=DepthLessEqual
; RUN: llc -filetype=obj %t/greater.ll -o %t/greater.dxbc
; RUN: obj2yaml %t/greater.dxbc | FileCheck %s -DSEM=SV_DepthGreaterEqual -DSV=DepthGE -DKIND=DepthGreaterEqual

; SV_Depth, SV_DepthLessEqual and SV_DepthGreaterEqual are written to the OSG1
; and PSV0 parts as an unallocated output element with their system value, and
; set DepthOutput in PSV0.

; CHECK: Name: OSG1
; CHECK:      Name: [[SEM]]{{$}}
; CHECK-NEXT: Index: 0
; CHECK-NEXT: SystemValue: [[SV]]{{$}}
; CHECK-NEXT: CompType: Float32
; CHECK-NEXT: Register: 4294967295
; CHECK-NEXT: Mask: 1
; CHECK-NEXT: ExclusiveMask: 14
; CHECK: Name: PSV0
; CHECK: DepthOutput: 1
; CHECK-NEXT: SampleFrequency: 0
; CHECK: SigOutputElements:
; CHECK:      Kind: Target
; CHECK:      Indices: [ 0 ]
; CHECK-NEXT: StartRow: 0
; CHECK-NEXT: Cols: 1
; CHECK-NEXT: StartCol: 0
; CHECK-NEXT: Allocated: false
; CHECK-NEXT: Kind: [[KIND]]{{$}}
; CHECK-NEXT: ComponentType: Float32

;--- depth.ll
target triple = "dxil-pc-shadermodel6.0-pixel"

define void @main() #0 {
  %a = call float @llvm.dx.load.input.f32(i32 0, i32 0, i8 0, i32 poison)
  call void @llvm.dx.store.output.f32(i32 0, i32 0, i8 0, float %a)
  call void @llvm.dx.store.output.f32(i32 1, i32 0, i8 0, float %a)
  ret void
}
attributes #0 = { "hlsl.shader"="pixel" }

!dx.valver = !{!10}
!10 = !{i32 1, i32 8}
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!3}
!2 = !{!5, !6}
!3 = !{i32 0, !"A", i32 9, i32 0, !7, i32 2, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, !"SV_Target", i32 9, i32 16, !7, i32 0, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!6 = !{i32 1, !"SV_Depth", i32 9, i32 17, !7, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!7 = !{i32 0}

;--- less.ll
target triple = "dxil-pc-shadermodel6.0-pixel"

define void @main() #0 {
  %a = call float @llvm.dx.load.input.f32(i32 0, i32 0, i8 0, i32 poison)
  call void @llvm.dx.store.output.f32(i32 0, i32 0, i8 0, float %a)
  call void @llvm.dx.store.output.f32(i32 1, i32 0, i8 0, float %a)
  ret void
}
attributes #0 = { "hlsl.shader"="pixel" }

!dx.valver = !{!10}
!10 = !{i32 1, i32 8}
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!3}
!2 = !{!5, !6}
!3 = !{i32 0, !"A", i32 9, i32 0, !7, i32 2, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, !"SV_Target", i32 9, i32 16, !7, i32 0, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!6 = !{i32 1, !"SV_DepthLessEqual", i32 9, i32 18, !7, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!7 = !{i32 0}

;--- greater.ll
target triple = "dxil-pc-shadermodel6.0-pixel"

define void @main() #0 {
  %a = call float @llvm.dx.load.input.f32(i32 0, i32 0, i8 0, i32 poison)
  call void @llvm.dx.store.output.f32(i32 0, i32 0, i8 0, float %a)
  call void @llvm.dx.store.output.f32(i32 1, i32 0, i8 0, float %a)
  ret void
}
attributes #0 = { "hlsl.shader"="pixel" }

!dx.valver = !{!10}
!10 = !{i32 1, i32 8}
!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!3}
!2 = !{!5, !6}
!3 = !{i32 0, !"A", i32 9, i32 0, !7, i32 2, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, !"SV_Target", i32 9, i32 16, !7, i32 0, i32 1, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!6 = !{i32 1, !"SV_DepthGreaterEqual", i32 9, i32 19, !7, i32 0, i32 1, i8 1, i32 -1, i8 -1, i8 0, i8 0, i32 0}
!7 = !{i32 0}
