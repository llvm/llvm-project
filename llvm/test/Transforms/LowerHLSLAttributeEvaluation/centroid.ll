; RUN: opt -S -passes=lower-hlsl-attribute-evaluation %s | FileCheck %s
; RUN: opt -disable-output -passes='lower-hlsl-attribute-evaluation,dce,print<dxil-signature>' %s 2>&1 | FileCheck %s --check-prefix=SIGNATURE

target triple = "dxil-pc-shadermodel6.3-pixel"

; CHECK-LABEL: define void @main
; CHECK: [[Y:%.*]] = call float @llvm.dx.eval.centroid.f32(i32 0, i32 1, i8 2)
; CHECK: insertelement <2 x float> poison, float [[Y]], i64 0
; CHECK: [[X:%.*]] = call float @llvm.dx.eval.centroid.f32(i32 0, i32 1, i8 1)
; CHECK: insertelement <2 x float> {{.*}}, float [[X]], i64 1
; CHECK-NOT: call {{.*}}@llvm.hlsl.evaluate.attribute.centroid
define void @main() #0 {
  %input = call <2 x float> @llvm.dx.load.input.v2f32(i32 0, i32 1, i8 1, i32 poison)
  %swizzle = shufflevector <2 x float> %input, <2 x float> poison, <2 x i32> <i32 1, i32 0>
  %value = call <2 x float> @llvm.hlsl.evaluate.attribute.centroid.v2f32(<2 x float> %swizzle)
  call void @llvm.dx.store.output.v2f32(i32 0, i32 0, i8 0, <2 x float> %value)
  %extra = call float @llvm.dx.eval.centroid.f32(i32 0, i32 0, i8 0)
  call void @llvm.dx.store.output.f32(i32 0, i32 0, i8 2, float %extra)
  ret void
}

attributes #0 = { "hlsl.shader"="pixel" }

!dx.semantic.signatures = !{!0}
!0 = !{ptr @main, !1, !2}
!1 = !{!3}
!2 = !{!4}
!3 = !{i32 0, !"COLOR", i32 9, i32 0, !5, i32 2, i32 2, i8 3, i32 0, i8 0, i8 0, i8 0, i32 0}
!4 = !{i32 0, !"SV_Target", i32 9, i32 16, !6, i32 0, i32 1, i8 3, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, i32 1}
!6 = !{i32 0}

; SIGNATURE: Semantic signatures for 'main':
; SIGNATURE-NEXT: Inputs: 1 elements, 2 vectors
; SIGNATURE-NEXT: 0: COLOR rows=2 cols=3 at 0:0 usage=7 dynamic=0
