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

; CHECK-LABEL: define float @dynamic_rows(
; CHECK: [[SCALED:%.*]] = mul i32 %index, 2
; CHECK: [[ROW:%.*]] = add i32 2, [[SCALED]]
; CHECK: [[RESULT:%.*]] = call float @llvm.dx.eval.centroid.f32(i32 0, i32 [[ROW]], i8 1)
; CHECK-NOT: @llvm.dx.eval.centroid
; CHECK: ret float [[RESULT]]
define float @dynamic_rows(i32 %index) #0 {
  %array = alloca [2 x <2 x float>], align 8
  %first = call <2 x float> @llvm.dx.load.input.v2f32(i32 0, i32 2, i8 0, i32 poison)
  %second = call <2 x float> @llvm.dx.load.input.v2f32(i32 0, i32 4, i8 0, i32 poison)
  store <2 x float> %first, ptr %array
  %next = getelementptr [2 x <2 x float>], ptr %array, i32 0, i32 1
  store <2 x float> %second, ptr %next
  %element = getelementptr [2 x <2 x float>], ptr %array, i32 0, i32 %index
  %vector = load <2 x float>, ptr %element
  %input = extractelement <2 x float> %vector, i32 1
  %result = call float @llvm.hlsl.evaluate.attribute.centroid.f32(float %input)
  ret float %result
}

; CHECK-LABEL: define float @reordered_rows(
; CHECK: [[ROW:%.*]] = select i1 {{.*}}, i32 1, i32 {{.*}}
; CHECK: [[RESULT:%.*]] = call float @llvm.dx.eval.centroid.f32(i32 0, i32 [[ROW]], i8 0)
; CHECK-NOT: @llvm.dx.eval.centroid
; CHECK: ret float [[RESULT]]
define float @reordered_rows(i32 %index) #0 {
  %array = alloca [3 x float], align 4
  %first = call float @llvm.dx.load.input.f32(i32 0, i32 0, i8 0, i32 poison)
  %second = call float @llvm.dx.load.input.f32(i32 0, i32 2, i8 0, i32 poison)
  %third = call float @llvm.dx.load.input.f32(i32 0, i32 1, i8 0, i32 poison)
  store float %first, ptr %array
  %next = getelementptr [3 x float], ptr %array, i32 0, i32 1
  store float %second, ptr %next
  %last = getelementptr [3 x float], ptr %array, i32 0, i32 2
  store float %third, ptr %last
  %element = getelementptr [3 x float], ptr %array, i32 0, i32 %index
  %input = load float, ptr %element
  %result = call float @llvm.hlsl.evaluate.attribute.centroid.f32(float %input)
  ret float %result
}

; CHECK-LABEL: define float @different_inputs(
; CHECK: [[FIRST:%.*]] = call float @llvm.dx.eval.centroid.f32(i32 0, i32 0, i8 0)
; CHECK-NOT: @llvm.dx.eval.centroid
; CHECK: [[SECOND:%.*]] = call float @llvm.dx.eval.centroid.f32(i32 1, i32 0, i8 0)
; CHECK-NOT: @llvm.dx.eval.centroid
; CHECK: [[RESULT:%.*]] = select i1 {{.*}}, float [[SECOND]], float [[FIRST]]
; CHECK: ret float [[RESULT]]
define float @different_inputs(i32 %index) #0 {
  %array = alloca [2 x float], align 4
  %first = call float @llvm.dx.load.input.f32(i32 0, i32 0, i8 0, i32 poison)
  %second = call float @llvm.dx.load.input.f32(i32 1, i32 0, i8 0, i32 poison)
  store float %first, ptr %array
  %next = getelementptr [2 x float], ptr %array, i32 0, i32 1
  store float %second, ptr %next
  %element = getelementptr [2 x float], ptr %array, i32 0, i32 %index
  %input = load float, ptr %element
  %result = call float @llvm.hlsl.evaluate.attribute.centroid.f32(float %input)
  ret float %result
}

attributes #0 = { "hlsl.shader"="pixel" }

!dx.semantic.signatures = !{!0, !7, !10, !15}
!0 = !{ptr @main, !1, !2}
!1 = !{!3}
!2 = !{!4}
!3 = !{i32 0, !"COLOR", i32 9, i32 0, !5, i32 2, i32 2, i8 3, i32 0, i8 0, i8 0, i8 0, i32 0}
!4 = !{i32 0, !"SV_Target", i32 9, i32 16, !6, i32 0, i32 1, i8 3, i32 0, i8 0, i8 0, i8 0, i32 0}
!5 = !{i32 0, i32 1}
!6 = !{i32 0}
!7 = !{ptr @dynamic_rows, !8, !2}
!8 = !{!9}
!9 = !{i32 0, !"COLOR", i32 9, i32 0, !13, i32 2, i32 5, i8 3, i32 0, i8 0, i8 0, i8 0, i32 0}
!10 = !{ptr @reordered_rows, !11, !2}
!11 = !{!12}
!12 = !{i32 0, !"COLOR", i32 9, i32 0, !14, i32 2, i32 3, i8 1, i32 0, i8 0, i8 0, i8 0, i32 0}
!13 = !{i32 0, i32 1, i32 2, i32 3, i32 4}
!14 = !{i32 0, i32 1, i32 2}
!15 = !{ptr @different_inputs, !16, !2}
!16 = !{!3, !17}
!17 = !{i32 1, !"OTHER", i32 9, i32 0, !6, i32 2, i32 1, i8 1, i32 2, i8 0, i8 0, i8 0, i32 0}

; SIGNATURE: Semantic signatures for 'main':
; SIGNATURE-NEXT: Inputs: 1 elements, 2 vectors
; SIGNATURE-NEXT: 0: COLOR rows=2 cols=3 at 0:0 usage=7 dynamic=0
; SIGNATURE: Semantic signatures for 'dynamic_rows':
; SIGNATURE-NEXT: Inputs: 1 elements, 5 vectors
; SIGNATURE-NEXT: 0: COLOR rows=5 cols=3 at 0:0 usage=3 dynamic=2
