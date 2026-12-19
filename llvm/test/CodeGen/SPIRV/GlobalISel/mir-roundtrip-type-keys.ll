; RUN: split-file %s %t
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector,+SPV_KHR_bfloat16,+SPV_KHR_cooperative_matrix -stop-after=spirv-postlegalizer %t/kernel.ll -o %t/kernel.mir
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector,+SPV_KHR_bfloat16,+SPV_KHR_cooperative_matrix %t/kernel.ll -o %t/kernel.ref.s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_EXT_long_vector,+SPV_KHR_bfloat16,+SPV_KHR_cooperative_matrix -start-after=spirv-postlegalizer %t/kernel.mir -o %t/kernel.s
; RUN: diff %t/kernel.ref.s %t/kernel.s
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -stop-after=spirv-postlegalizer %t/shader.ll -o %t/shader.mir
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -start-after=spirv-postlegalizer %t/shader.mir -o - | FileCheck %t/shader.ll
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -spirv-enable-remove-unused-resources=false -stop-after=spirv-postlegalizer %t/layout.ll -o %t/layout.mir
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -spirv-enable-remove-unused-resources=false %t/layout.ll -o %t/layout.ref.s
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -spirv-enable-remove-unused-resources=false -start-after=spirv-postlegalizer %t/layout.mir -o %t/layout.s
; RUN: diff %t/layout.ref.s %t/layout.s
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -verify-machineinstrs -stop-after=spirv-postlegalizer %t/image.ll -o %t/image.mir
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -verify-machineinstrs %t/image.ll -o %t/image.ref.s
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -verify-machineinstrs -start-after=spirv-postlegalizer %t/image.mir -o %t/image.s
; RUN: diff %t/image.ref.s %t/image.s
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -stop-after=spirv-postlegalizer %t/vkbuffer.ll -o %t/vkbuffer.mir
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute %t/vkbuffer.ll -o %t/vkbuffer.ref.s
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -start-after=spirv-postlegalizer %t/vkbuffer.mir -o %t/vkbuffer.s
; RUN: diff %t/vkbuffer.ref.s %t/vkbuffer.s
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -stop-after=spirv-postlegalizer %t/pushconstant.ll -o %t/pushconstant.mir
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute %t/pushconstant.ll -o %t/pushconstant.ref.s
; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute -start-after=spirv-postlegalizer %t/pushconstant.mir -o %t/pushconstant.s
; RUN: diff %t/pushconstant.ref.s %t/pushconstant.s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_cooperative_matrix -stop-after=spirv-postlegalizer %t/coopnull.ll -o %t/coopnull.mir
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_cooperative_matrix %t/coopnull.ll -o %t/coopnull.ref.s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_cooperative_matrix -start-after=spirv-postlegalizer %t/coopnull.mir -o %t/coopnull.s
; RUN: diff %t/coopnull.ref.s %t/coopnull.s
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_untyped_pointers -stop-after=spirv-postlegalizer %t/untyped.ll -o %t/untyped.mir
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown --spirv-ext=+SPV_KHR_untyped_pointers -start-after=spirv-postlegalizer -stop-after=instruction-select %t/untyped.mir -o - | FileCheck %t/untyped.ll
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown -stop-after=spirv-postlegalizer %t/pipe.ll -o %t/pipe.mir
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown -start-after=spirv-postlegalizer -stop-after=instruction-select %t/pipe.mir -o - | FileCheck %t/pipe.ll

;--- kernel.ll
%S = type { ptr addrspace(1), i32 }
%Opaque = type opaque

@named = addrspace(1) global %S zeroinitializer
@literal = addrspace(1) global { i32, [4 x float] } zeroinitializer
@packed = addrspace(1) global <{ i8, i32 }> zeroinitializer
@event = addrspace(1) global target("spirv.Event") poison
@devent = addrspace(1) global target("spirv.DeviceEvent") poison
@queue = addrspace(1) global target("spirv.Queue") poison
@sampled = addrspace(1) global target("spirv.SampledImage", void, 1, 0, 0, 0, 0, 0, 0) poison
@opaque = external addrspace(1) global %Opaque
@pipe = addrspace(1) global target("spirv.Pipe", 0) poison
@rid = addrspace(1) global target("spirv.ReserveId") poison
@ps = addrspace(1) global target("spirv.PipeStorage") poison
@cm = addrspace(1) global target("spirv.CooperativeMatrixKHR", float, 3, 12, 12, 2) poison

define spir_kernel void @k(ptr addrspace(1) %o, ptr addrspace(1) %f, i32 %i, half %h, double %d, bfloat %b, <2 x float> %v, <7 x i8> %w, ptr addrspace(3) %l, target("spirv.Image", void, 1, 0, 0, 0, 0, 0, 0) %img, target("spirv.Sampler") %smp) {
  %s = load %S, ptr addrspace(1) @named
  store %S %s, ptr addrspace(1) %o
  %p = getelementptr { i32, [4 x float] }, ptr addrspace(1) @literal, i32 0, i32 1, i32 %i
  %x = load float, ptr addrspace(1) %p
  %c = fcmp olt float %x, 1.0
  %m = select i1 %c, float %x, float 1.0
  store float %m, ptr addrspace(1) %f
  %q = getelementptr <{ i8, i32 }>, ptr addrspace(1) @packed, i32 0, i32 1
  %y = load i32, ptr addrspace(1) %q
  store i32 %y, ptr addrspace(1) %f
  %e = call spir_func target("spirv.Event") @__spirv_GroupAsyncCopy(i32 2, ptr addrspace(3) %l, ptr addrspace(1) %f, i32 1, i32 1, target("spirv.Event") zeroinitializer)
  store target("spirv.Event") %e, ptr addrspace(1) @event
  %de = call spir_func target("spirv.DeviceEvent") @__spirv_CreateUserEvent()
  store target("spirv.DeviceEvent") %de, ptr addrspace(1) @devent
  %dq = call spir_func target("spirv.Queue") @__spirv_GetDefaultQueue()
  store target("spirv.Queue") %dq, ptr addrspace(1) @queue
  %si = call spir_func target("spirv.SampledImage", void, 1, 0, 0, 0, 0, 0, 0) @_Z20__spirv_SampledImagePU3AS1K34__spirv_Image__void_1_0_0_0_0_0_0PU3AS2K15__spirv_Sampler(target("spirv.Image", void, 1, 0, 0, 0, 0, 0, 0) %img, target("spirv.Sampler") %smp)
  store target("spirv.SampledImage", void, 1, 0, 0, 0, 0, 0, 0) %si, ptr addrspace(1) @sampled
  ret void
}

declare spir_func target("spirv.Event") @__spirv_GroupAsyncCopy(i32, ptr addrspace(3), ptr addrspace(1), i32, i32, target("spirv.Event"))
declare spir_func target("spirv.DeviceEvent") @__spirv_CreateUserEvent()
declare spir_func target("spirv.Queue") @__spirv_GetDefaultQueue()
declare spir_func target("spirv.SampledImage", void, 1, 0, 0, 0, 0, 0, 0) @_Z20__spirv_SampledImagePU3AS1K34__spirv_Image__void_1_0_0_0_0_0_0PU3AS2K15__spirv_Sampler(target("spirv.Image", void, 1, 0, 0, 0, 0, 0, 0), target("spirv.Sampler"))

;--- shader.ll
; A and B share members but not offsets, so each keeps its own struct.

; CHECK-DAG: OpMemberDecorate %[[#A:]] 2 Offset 16
; CHECK-DAG: OpMemberDecorate %[[#B:]] 2 Offset 8
; CHECK-DAG: %[[#A_PTR:]] = OpTypePointer Uniform %[[#A]]
; CHECK-DAG: %[[#B_PTR:]] = OpTypePointer Uniform %[[#B]]
; CHECK-DAG: %[[#]] = OpVariable %[[#A_PTR]] Uniform
; CHECK-DAG: %[[#]] = OpVariable %[[#B_PTR]] Uniform

%struct.RuntimeArray = type { [0 x i32] }

@A = external hidden local_unnamed_addr addrspace(12) global <{ float, target("spirv.Padding", 12), float }>, align 16
@B = external hidden local_unnamed_addr addrspace(12) global <{ float, i32, float }>, align 4
@buf = external addrspace(11) global %struct.RuntimeArray

define void @main() #0 {
entry:
  %pa = getelementptr inbounds i8, ptr addrspace(12) @A, i64 16
  %a = load float, ptr addrspace(12) %pa
  %pb = getelementptr inbounds i8, ptr addrspace(12) @B, i64 8
  %b = load float, ptr addrspace(12) %pb
  %s = fadd float %a, %b
  %i = fptoui float %s to i32
  %p = call ptr addrspace(11) (ptr addrspace(11), ...) @llvm.structured.gep.p11(ptr addrspace(11) elementtype(%struct.RuntimeArray) @buf, i32 0, i32 0)
  store i32 %i, ptr addrspace(11) %p
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }

;--- layout.ll
; The spirv.Layout struct is named %L but must not take the key of @G.

%L = type { i32, i32 }

@.str = private unnamed_addr constant [2 x i8] c"B\00"
@G = external addrspace(11) global %L

define void @main() #0 {
entry:
  %h = call target("spirv.VulkanBuffer", target("spirv.Layout", %L, 8, 4, 0), 2, 0) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_tspirv.Layout_sLs_8_4_0t_2_0t(i32 0, i32 0, i32 1, i32 0, ptr @.str)
  %p = getelementptr inbounds i8, ptr addrspace(11) @G, i64 4
  %v = load i32, ptr addrspace(11) %p
  store i32 %v, ptr addrspace(11) @G
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }

;--- image.ll
; Only spirv.SignedImage accesses get SignExtend, so each image must keep its
; signedness.

@.str = private unnamed_addr constant [2 x i8] c"A\00"

define void @main() #0 {
entry:
  %img = call target("spirv.Image", float, 1, 2, 0, 0, 1, 0) @llvm.spv.resource.handlefrombinding.tspirv.Image_f32_1_2_0_0_1_0t(i32 0, i32 0, i32 1, i32 0, ptr @.str)
  %smp = call target("spirv.Sampler") @llvm.spv.resource.handlefrombinding.tspirv.Samplert(i32 0, i32 1, i32 1, i32 0, ptr @.str)
  %v = call <4 x float> @llvm.spv.resource.sample.v4f32.tspirv.Image_f32_1_2_0_0_1_0t.tspirv.Samplert.v2f32.v2i32(target("spirv.Image", float, 1, 2, 0, 0, 1, 0) %img, target("spirv.Sampler") %smp, <2 x float> zeroinitializer, <2 x i32> zeroinitializer)
  %f = extractelement <4 x float> %v, i64 0
  %i = fptosi float %f to i32
  %buf = call target("spirv.SignedImage", i32, 5, 2, 0, 0, 2, 0) @llvm.spv.resource.handlefrombinding.tspirv.SignedImage_i32_5_2_0_0_2_0t(i32 0, i32 2, i32 1, i32 0, ptr @.str)
  %p = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.SignedImage_i32_5_2_0_0_2_0t(target("spirv.SignedImage", i32, 5, 2, 0, 0, 2, 0) %buf, i32 0)
  %x = load i32, ptr addrspace(11) %p
  %s = add i32 %x, %i
  store i32 %s, ptr addrspace(11) %p
  %ubuf = call target("spirv.Image", i32, 5, 2, 0, 0, 2, 33) @llvm.spv.resource.handlefrombinding.tspirv.Image_i32_5_2_0_0_2_33t(i32 0, i32 3, i32 1, i32 0, ptr @.str)
  %up = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.Image_i32_5_2_0_0_2_33t(target("spirv.Image", i32, 5, 2, 0, 0, 2, 33) %ubuf, i32 0)
  %ux = load i32, ptr addrspace(11) %up
  %us = add i32 %ux, %s
  store i32 %us, ptr addrspace(11) %up
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }

;--- vkbuffer.ll
; Storage buffer pointers and the push constant block keep their vkbuffer keys,
; so selection reuses them instead of declaring new types.

%PC = type { <4 x float>, i32 }

@.str = private unnamed_addr constant [2 x i8] c"A\00"
@.str.1 = private unnamed_addr constant [2 x i8] c"B\00"
@pc = external hidden addrspace(13) externally_initialized global %PC, align 1

define void @main() #0 {
entry:
  %rw = call target("spirv.VulkanBuffer", [0 x float], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0f32_12_1t(i32 0, i32 0, i32 1, i32 0, ptr @.str)
  %cnt = call target("spirv.VulkanBuffer", i32, 12, 1) @llvm.spv.resource.counterhandlefromimplicitbinding.tspirv.VulkanBuffer_i32_12_1t.tspirv.VulkanBuffer_a0f32_12_1t(target("spirv.VulkanBuffer", [0 x float], 12, 1) %rw, i32 0, i32 0)
  %ro = call target("spirv.VulkanBuffer", [0 x float], 12, 0) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0f32_12_0t(i32 0, i32 1, i32 1, i32 0, ptr @.str.1)
  %i = call i32 @llvm.spv.resource.updatecounter.tspirv.VulkanBuffer_i32_12_1t(target("spirv.VulkanBuffer", i32, 12, 1) %cnt, i8 1)
  %j = load i32, ptr addrspace(13) getelementptr inbounds nuw (%PC, ptr addrspace(13) @pc, i32 0, i32 1), align 1
  %rp = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0f32_12_0t(target("spirv.VulkanBuffer", [0 x float], 12, 0) %ro, i32 %j)
  %x = load float, ptr addrspace(11) %rp
  %wp = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0f32_12_1t(target("spirv.VulkanBuffer", [0 x float], 12, 1) %rw, i32 %i)
  store float %x, ptr addrspace(11) %wp
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }

;--- pushconstant.ll
; Explicit layout copies of %S precede the push constant block, which still
; takes %S for its vkbuffer key.

%S = type { <4 x float>, i32 }

@.str = private unnamed_addr constant [2 x i8] c"A\00"
@pc = external hidden addrspace(13) externally_initialized global %S, align 1

define void @main() #0 {
entry:
  %k = load i32, ptr addrspace(13) getelementptr inbounds nuw (%S, ptr addrspace(13) @pc, i32 0, i32 1), align 1
  %rw = call target("spirv.VulkanBuffer", [0 x %S], 12, 1) @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0sl_12_1t(i32 0, i32 1, i32 1, i32 0, ptr @.str)
  %p = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0sl_12_1t(target("spirv.VulkanBuffer", [0 x %S], 12, 1) %rw, i32 %k)
  %v = load %S, ptr addrspace(11) %p
  %e = extractvalue %S %v, 1
  %f = getelementptr inbounds %S, ptr addrspace(11) %p, i32 0, i32 1
  store i32 %e, ptr addrspace(11) %f
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }

;--- untyped.ll
; Module analysis would merge a duplicate untyped pointer type, so check the MIR.

; CHECK: OpTypeUntypedPointerKHR 5
; CHECK-NOT: OpTypeUntypedPointerKHR

@g = addrspace(1) global i32 0

define spir_kernel void @k(ptr addrspace(1) %o) {
  %v = load i32, ptr addrspace(1) @g
  store i32 %v, ptr addrspace(1) %o
  ret void
}

;--- coopnull.ll
; The matrix Use operand reuses the OpConstantNull built for MaxByteOffsetId 0.

@cm = addrspace(1) global target("spirv.CooperativeMatrixKHR", float, 3, 12, 12, 0) poison
@cm2 = addrspace(1) global target("spirv.CooperativeMatrixKHR", float, 3, 12, 12, 0) poison

define spir_kernel void @k() !spirv.Decorations !0 {
  %v = load target("spirv.CooperativeMatrixKHR", float, 3, 12, 12, 0), ptr addrspace(1) @cm
  store target("spirv.CooperativeMatrixKHR", float, 3, 12, 12, 0) %v, ptr addrspace(1) @cm2
  ret void
}

!0 = !{!1}
!1 = !{i32 47, i32 0}

;--- pipe.ll
; Module analysis would merge a duplicate pipe pointer type, so check the MIR.

; CHECK: %[[#WO:]]:type = OpTypePipe 1
; CHECK: OpTypePointer 5, %[[#WO]]
; CHECK-NOT: OpTypePipe 1
; CHECK-NOT: OpTypePointer 5, %[[#WO]]

@ro = addrspace(1) global target("spirv.Pipe", 0) poison
@wo = addrspace(1) global target("spirv.Pipe", 1) poison

define spir_kernel void @k(ptr addrspace(1) %o) {
  %p = load target("spirv.Pipe", 1), ptr addrspace(1) @wo
  store target("spirv.Pipe", 1) %p, ptr addrspace(1) %o
  ret void
}
