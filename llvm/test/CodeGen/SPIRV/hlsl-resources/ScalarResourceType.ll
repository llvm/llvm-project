; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-vulkan-library %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-vulkan-library %s -o - -filetype=obj | spirv-val %}

@.str.int_buf = private unnamed_addr constant [7 x i8] c"IntBuf\00", align 1
@.str.float_buf = private unnamed_addr constant [9 x i8] c"FloatBuf\00", align 1

; CHECK-DAG: OpDecorate %[[#IntBufferVar:]] DescriptorSet 16
; CHECK-DAG: OpDecorate %[[#IntBufferVar]] Binding 7
; CHECK-DAG: OpDecorate %[[#FloatBufferVar:]] DescriptorSet 16
; CHECK-DAG: OpDecorate %[[#FloatBufferVar]] Binding 7

; CHECK-DAG: %[[#float:]] = OpTypeFloat 32
; CHECK-DAG: %[[#int:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#RWBufferTypeInt:]] = OpTypeImage %[[#int]] Buffer 2 0 0 2 R32i {{$}}
; CHECK-DAG: %[[#RWBufferTypeFloat:]] = OpTypeImage %[[#float]] Buffer 2 0 0 2 R32f {{$}}
; CHECK-DAG: %[[#IntBufferPtrType:]] = OpTypePointer UniformConstant %[[#RWBufferTypeInt]]
; CHECK-DAG: %[[#FloatBufferPtrType:]] = OpTypePointer UniformConstant %[[#RWBufferTypeFloat]]
; CHECK-DAG: %[[#IntBufferVar]] = OpVariable %[[#IntBufferPtrType]] UniformConstant
; CHECK-DAG: %[[#FloatBufferVar]] = OpVariable %[[#FloatBufferPtrType]] UniformConstant

; CHECK: %[[#]] = OpFunction %[[#]] DontInline %[[#]]
; CHECK-NEXT: OpLabel
define void @RWBufferLoad() #0 {
; CHECK: %[[#buffer:]] = OpLoad %[[#RWBufferTypeInt]] %[[#IntBufferVar]]
  %buffer0 = call target("spirv.Image", i32, 5, 2, 0, 0, 2, 24)
      @llvm.spv.resource.handlefrombinding.tspirv.Image_f32_5_2_0_0_2_24(
          i32 16, i32 7, i32 1, i32 0, ptr nonnull @.str.int_buf)
  %ptr0 = tail call noundef nonnull align 4 dereferenceable(4) ptr @llvm.spv.resource.getpointer.p0.tspirv.Image_f32_5_2_0_0_2_0t(target("spirv.Image", i32, 5, 2, 0, 0, 2, 24) %buffer0, i32 0)
  store i32 0, ptr %ptr0, align 4

; Make sure we use the same variable with multiple loads.
; CHECK: %[[#buffer:]] = OpLoad %[[#RWBufferTypeInt]] %[[#IntBufferVar]]
  %buffer1 = call target("spirv.Image", i32, 5, 2, 0, 0, 2, 24)
      @llvm.spv.resource.handlefrombinding.tspirv.Image_f32_5_2_0_0_2_24(
          i32 16, i32 7, i32 1, i32 0, ptr nonnull @.str.int_buf)
  %ptr1 = tail call noundef nonnull align 4 dereferenceable(4) ptr @llvm.spv.resource.getpointer.p0.tspirv.Image_f32_5_2_0_0_2_0t(target("spirv.Image", i32, 5, 2, 0, 0, 2, 24) %buffer1, i32 0)
  store i32 0, ptr %ptr1, align 4
  ret void
}

; CHECK: %[[#]] = OpFunction %[[#]] DontInline %[[#]]
; CHECK-NEXT: OpLabel
define void @UseDifferentGlobalVar() #0 {
; Make sure we use a different variable from the first function. They have
; different types.
; CHECK: %[[#buffer:]] = OpLoad %[[#RWBufferTypeFloat]] %[[#FloatBufferVar]]
  %buffer0 = call target("spirv.Image", float, 5, 2, 0, 0, 2, 3)
      @llvm.spv.resource.handlefrombinding.tspirv.Image_f32_5_2_0_0_2_3(
          i32 16, i32 7, i32 1, i32 0, ptr nonnull @.str.float_buf )
  %ptr0 = tail call noundef nonnull align 4 dereferenceable(4) ptr @llvm.spv.resource.getpointer.p0.tspirv.Image_f32_5_2_0_0_2_0t(target("spirv.Image", float, 5, 2, 0, 0, 2, 3) %buffer0, i32 0)
  store float 0.0, ptr %ptr0, align 4
  ret void
}

; CHECK: %[[#]] = OpFunction %[[#]] DontInline %[[#]]
; CHECK-NEXT: OpLabel
define void @ReuseGlobalVarFromFirstFunction() #0 {
; Make sure we use the same variable as the first function. They should be the
; same in case one function calls the other.
; CHECK: %[[#buffer:]] = OpLoad %[[#RWBufferTypeInt]] %[[#IntBufferVar]]
  %buffer1 = call target("spirv.Image", i32, 5, 2, 0, 0, 2, 24)
      @llvm.spv.resource.handlefrombinding.tspirv.Image_f32_5_2_0_0_2_24(
          i32 16, i32 7, i32 1, i32 0, ptr nonnull @.str.int_buf)
  %ptr1 = tail call noundef nonnull align 4 dereferenceable(4) ptr @llvm.spv.resource.getpointer.p0.tspirv.Image_f32_5_2_0_0_2_0t(target("spirv.Image", i32, 5, 2, 0, 0, 2, 24) %buffer1, i32 0)
  store i32 0, ptr %ptr1, align 4
  ret void
}

attributes #0 = { convergent noinline norecurse "frame-pointer"="all" "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" "no-trapping-math"="true" "stack-protector-buffer-size"="8" }
