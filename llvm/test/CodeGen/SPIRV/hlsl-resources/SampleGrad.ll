; RUN: llc -O0 -mtriple=spirv-vulkan-compute %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-vulkan-compute %s -o - -filetype=obj | spirv-val %}

; CHECK-DAG: OpCapability Shader

; CHECK-DAG: %[[#float:]] = OpTypeFloat 32
; CHECK-DAG: %[[#v4float:]] = OpTypeVector %[[#float]] 4
; CHECK-DAG: %[[#image:]] = OpTypeImage %[[#float]] 2D 2 0 0 1 Unknown
; CHECK-DAG: %[[#sampled_image:]] = OpTypeSampledImage %[[#image]]
; CHECK-DAG: %[[#sampler:]] = OpTypeSampler
; CHECK-DAG: %[[#v2float:]] = OpTypeVector %[[#float]] 2
; CHECK-DAG: %[[#v2int:]] = OpTypeVector %[[#int:]] 2
; CHECK-DAG: %[[#coord0:]] = OpConstantNull %[[#v2float]]
; CHECK-DAG: %[[#ddx:]] = OpConstantComposite %[[#v2float]] %[[float_val:[0-9]+]] %[[float_val]]
; CHECK-DAG: %[[#ddy:]] = OpConstantComposite %[[#v2float]] %[[float_val2:[0-9]+]] %[[float_val2]]
; CHECK-DAG: %[[#offset1_val:]] = OpConstant %[[#int]] 1
; CHECK-DAG: %[[#offset1:]] = OpConstantComposite %[[#v2int]] %[[#offset1_val]] %[[#offset1_val]]
; CHECK-DAG: %[[#minlod_val:]] = OpConstant %[[#float]] 1

@.str = private unnamed_addr constant [4 x i8] c"img\00", align 1
@.str.1 = private unnamed_addr constant [5 x i8] c"samp\00", align 1
@.str.2 = private unnamed_addr constant [4 x i8] c"out\00", align 1

define void @main() {
entry:
  %img = tail call target("spirv.Image", float, 1, 2, 0, 0, 1, 0) @llvm.spv.resource.handlefrombinding.tspirv.Image_f32_1_2_0_0_1_0t(i32 0, i32 0, i32 1, i32 0, ptr @.str)
  %sampler = tail call target("spirv.Sampler") @llvm.spv.resource.handlefrombinding.tspirv.Samplert(i32 0, i32 1, i32 1, i32 0, ptr @.str.1)
  
; CHECK: %[[#img_val:]] = OpLoad %[[#image]]
; CHECK: %[[#sampler_val:]] = OpLoad %[[#sampler]]
; CHECK: %[[#si:]] = OpSampledImage %[[#sampled_image]] %[[#img_val]] %[[#sampler_val]]
; CHECK: %[[#res0:]] = OpImageSampleExplicitLod %[[#v4float]] %[[#si]] %[[#coord0]] Grad %[[#ddx]] %[[#ddy]]{{[ ]*$}}
  %res0 = call <4 x float> @llvm.spv.resource.samplegrad.v4f32.tspirv.Image_f32_1_2_0_0_1_0t.tspirv.Samplert.v2f32.v2f32.v2f32.v2i32(target("spirv.Image", float, 1, 2, 0, 0, 1, 0) %img, target("spirv.Sampler") %sampler, <2 x float> <float 0.0, float 0.0>, <2 x float> <float 0.5, float 0.5>, <2 x float> <float 0.25, float 0.25>, <2 x i32> zeroinitializer)

; CHECK: %[[#img_val2:]] = OpLoad %[[#image]]
; CHECK: %[[#sampler_val2:]] = OpLoad %[[#sampler]]
; CHECK: %[[#si2:]] = OpSampledImage %[[#sampled_image]] %[[#img_val2]] %[[#sampler_val2]]
; CHECK: %[[#res1:]] = OpImageSampleExplicitLod %[[#v4float]] %[[#si2]] %[[#coord0]] Grad|ConstOffset %[[#ddx]] %[[#ddy]] %[[#offset1]]{{[ ]*$}}
  %res1 = call <4 x float> @llvm.spv.resource.samplegrad.v4f32.tspirv.Image_f32_1_2_0_0_1_0t.tspirv.Samplert.v2f32.v2f32.v2f32.v2i32(target("spirv.Image", float, 1, 2, 0, 0, 1, 0) %img, target("spirv.Sampler") %sampler, <2 x float> <float 0.0, float 0.0>, <2 x float> <float 0.5, float 0.5>, <2 x float> <float 0.25, float 0.25>, <2 x i32> <i32 1, i32 1>)

; CHECK: %[[#img_val3:]] = OpLoad %[[#image]]
; CHECK: %[[#sampler_val3:]] = OpLoad %[[#sampler]]
; CHECK: %[[#si3:]] = OpSampledImage %[[#sampled_image]] %[[#img_val3]] %[[#sampler_val3]]
; CHECK: %[[#res2:]] = OpImageSampleExplicitLod %[[#v4float]] %[[#si3]] %[[#coord0]] Grad|MinLod %[[#ddx]] %[[#ddy]] %[[#minlod_val]]{{[ ]*$}}
  %res2 = call <4 x float> @llvm.spv.resource.samplegrad.clamp.v4f32.tspirv.Image_f32_1_2_0_0_1_0t.tspirv.Samplert.v2f32.v2f32.v2f32.v2i32(target("spirv.Image", float, 1, 2, 0, 0, 1, 0) %img, target("spirv.Sampler") %sampler, <2 x float> <float 0.0, float 0.0>, <2 x float> <float 0.5, float 0.5>, <2 x float> <float 0.25, float 0.25>, <2 x i32> zeroinitializer, float 1.0)

; CHECK: %[[#img_val4:]] = OpLoad %[[#image]]
; CHECK: %[[#sampler_val4:]] = OpLoad %[[#sampler]]
; CHECK: %[[#si4:]] = OpSampledImage %[[#sampled_image]] %[[#img_val4]] %[[#sampler_val4]]
; CHECK: %[[#res3:]] = OpImageSampleExplicitLod %[[#v4float]] %[[#si4]] %[[#coord0]] Grad|ConstOffset|MinLod %[[#ddx]] %[[#ddy]] %[[#offset1]] %[[#minlod_val]]{{[ ]*$}}
  %res3 = call <4 x float> @llvm.spv.resource.samplegrad.clamp.v4f32.tspirv.Image_f32_1_2_0_0_1_0t.tspirv.Samplert.v2f32.v2f32.v2f32.v2i32(target("spirv.Image", float, 1, 2, 0, 0, 1, 0) %img, target("spirv.Sampler") %sampler, <2 x float> <float 0.0, float 0.0>, <2 x float> <float 0.5, float 0.5>, <2 x float> <float 0.25, float 0.25>, <2 x i32> <i32 1, i32 1>, float 1.0)

  %tmp0 = fadd <4 x float> %res0, %res1
  %tmp1 = fadd <4 x float> %res2, %res3
  %res = fadd <4 x float> %tmp0, %tmp1

  %out = tail call target("spirv.Image", float, 5, 2, 0, 0, 2, 1) @llvm.spv.resource.handlefrombinding.tspirv.Image_f32_5_2_0_0_2_1t(i32 0, i32 2, i32 1, i32 0, ptr @.str.2)
  %out_ptr = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.Image_f32_5_2_0_0_2_1t(target("spirv.Image", float, 5, 2, 0, 0, 2, 1) %out, i32 0)
  store <4 x float> %res, ptr addrspace(11) %out_ptr
  ret void
}

declare target("spirv.Image", float, 1, 2, 0, 0, 1, 0) @llvm.spv.resource.handlefrombinding.tspirv.Image_f32_1_2_0_0_1_0t(i32, i32, i32, i32, ptr)
declare target("spirv.Sampler") @llvm.spv.resource.handlefrombinding.tspirv.Samplert(i32, i32, i32, i32, ptr)
declare <4 x float> @llvm.spv.resource.samplegrad.v4f32.tspirv.Image_f32_1_2_0_0_1_0t.tspirv.Samplert.v2f32.v2f32.v2f32.v2i32(target("spirv.Image", float, 1, 2, 0, 0, 1, 0), target("spirv.Sampler"), <2 x float>, <2 x float>, <2 x float>, <2 x i32>)
declare <4 x float> @llvm.spv.resource.samplegrad.clamp.v4f32.tspirv.Image_f32_1_2_0_0_1_0t.tspirv.Samplert.v2f32.v2f32.v2f32.v2i32(target("spirv.Image", float, 1, 2, 0, 0, 1, 0), target("spirv.Sampler"), <2 x float>, <2 x float>, <2 x float>, <2 x i32>, float)
declare target("spirv.Image", float, 5, 2, 0, 0, 2, 1) @llvm.spv.resource.handlefrombinding.tspirv.Image_f32_5_2_0_0_2_1t(i32, i32, i32, i32, ptr)
declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.Image_f32_5_2_0_0_2_1t(target("spirv.Image", float, 5, 2, 0, 0, 2, 1), i32)