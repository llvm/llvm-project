; RUN: opt -S -passes=lower-hlsl-attribute-evaluation %s | FileCheck %s

target triple = "spirv-unknown-vulkan-library"

@color = external addrspace(7) constant [2 x float], !spirv.Decorations !0
@members = external addrspace(7) constant { float, float }, !spirv.Decorations !2
@index = external addrspace(7) constant i32, !spirv.Decorations !4
@output = external addrspace(8) global float, !spirv.Decorations !0

; CHECK-LABEL: define void @dynamic_array(
; CHECK: [[INDEX:%.*]] = load i32, ptr addrspace(7) @index
; CHECK: [[POINTER:%.*]] = getelementptr [4 x i8], ptr addrspace(7) @color, i32 [[INDEX]]
; CHECK: [[RESULT:%.*]] = call float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7) [[POINTER]])
; CHECK-NOT: @llvm.spv.eval.centroid
; CHECK: store float [[RESULT]], ptr addrspace(8) @output
define void @dynamic_array() #0 {
  %array = alloca [2 x float], align 4
  %color = load [2 x float], ptr addrspace(7) @color
  %first = extractvalue [2 x float] %color, 0
  %second = extractvalue [2 x float] %color, 1
  store float %first, ptr %array
  %next = getelementptr [2 x float], ptr %array, i32 0, i32 1
  store float %second, ptr %next
  %index = load i32, ptr addrspace(7) @index
  %element = getelementptr [2 x float], ptr %array, i32 0, i32 %index
  %input = load float, ptr %element
  %result = call float @llvm.hlsl.evaluate.attribute.centroid.f32(float %input)
  store float %result, ptr addrspace(8) @output
  ret void
}

; CHECK-LABEL: define void @struct_members(
; CHECK: [[FIRST:%.*]] = call float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7) @members)
; CHECK: [[SECOND:%.*]] = call float @llvm.spv.eval.centroid.f32.p7(ptr addrspace(7) getelementptr inbounds nuw (i8, ptr addrspace(7) @members, i32 4))
; CHECK: [[RESULT:%.*]] = select i1 {{.*}}, float [[SECOND]], float [[FIRST]]
; CHECK: store float [[RESULT]], ptr addrspace(8) @output
define void @struct_members() #0 {
  %array = alloca [2 x float], align 4
  %members = load { float, float }, ptr addrspace(7) @members
  %first = extractvalue { float, float } %members, 0
  %second = extractvalue { float, float } %members, 1
  store float %first, ptr %array
  %next = getelementptr [2 x float], ptr %array, i32 0, i32 1
  store float %second, ptr %next
  %index = load i32, ptr addrspace(7) @index
  %element = getelementptr [2 x float], ptr %array, i32 0, i32 %index
  %input = load float, ptr %element
  %result = call float @llvm.hlsl.evaluate.attribute.centroid.f32(float %input)
  store float %result, ptr addrspace(8) @output
  ret void
}

attributes #0 = { "hlsl.shader"="pixel" }
!0 = !{!1}
!1 = !{i32 30, i32 0}
!2 = !{!3}
!3 = !{i32 30, i32 1}
!4 = !{!5, !6}
!5 = !{i32 30, i32 2}
!6 = !{i32 14}
