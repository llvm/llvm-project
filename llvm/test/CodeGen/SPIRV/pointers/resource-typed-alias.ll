; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute \
; RUN:   %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A descriptor can have separate typed views at the same binding.
; CHECK-DAG: OpDecorate %[[#WORD_BUF:]] DescriptorSet 0
; CHECK-DAG: OpDecorate %[[#WORD_BUF]] Binding 0
; CHECK-DAG: OpDecorate %[[#WIDE_BUF:]] DescriptorSet 0
; CHECK-DAG: OpDecorate %[[#WIDE_BUF]] Binding 0
; CHECK: OpAtomicAnd
; CHECK: OpAtomicAnd

@name = private unnamed_addr constant [4 x i8] c"Buf\00"

define void @main() #0 {
  %word.handle = call target("spirv.VulkanBuffer", [0 x i32], 12, 1)
      @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(
          i32 0, i32 0, i32 1, i32 0, ptr @name)
  %wide.handle = call target("spirv.VulkanBuffer", [0 x i64], 12, 1)
      @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i64_12_1t(
          i32 0, i32 0, i32 1, i32 0, ptr @name)
  %word.ptr = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t.i32(
      target("spirv.VulkanBuffer", [0 x i32], 12, 1) %word.handle, i32 0)
  %wide.ptr = call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i64_12_1t.i32(
      target("spirv.VulkanBuffer", [0 x i64], 12, 1) %wide.handle, i32 0)
  %old.word = atomicrmw and ptr addrspace(11) %word.ptr, i32 1
      syncscope("device") monotonic, align 4
  %old.wide = atomicrmw and ptr addrspace(11) %wide.ptr, i64 1
      syncscope("device") monotonic, align 8
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }

declare target("spirv.VulkanBuffer", [0 x i32], 12, 1)
    @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i32_12_1t(i32, i32, i32, i32, ptr)
declare target("spirv.VulkanBuffer", [0 x i64], 12, 1)
    @llvm.spv.resource.handlefrombinding.tspirv.VulkanBuffer_a0i64_12_1t(i32, i32, i32, i32, ptr)
declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i32_12_1t.i32(
    target("spirv.VulkanBuffer", [0 x i32], 12, 1), i32)
declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.tspirv.VulkanBuffer_a0i64_12_1t.i32(
    target("spirv.VulkanBuffer", [0 x i64], 12, 1), i32)
