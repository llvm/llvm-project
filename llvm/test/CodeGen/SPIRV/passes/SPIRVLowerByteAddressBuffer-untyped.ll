; RUN: opt -S -mtriple=spirv1.6-unknown-vulkan1.3-library -spirv-ext=+SPV_KHR_untyped_pointers -passes=spirv-lower-resource-names,spirv-lower-byte-address-buffer,verify %s | FileCheck %s --implicit-check-not=resource.view

@name = private unnamed_addr constant [4 x i8] c"buf\00"

; With untyped pointers, raw buffer accesses address the original byte buffer
; at the byte offset directly. No aliased views are created and vectors are
; not scalarized.

; CHECK-LABEL: define i32 @scalar(i32 %offset)
; CHECK: %[[H:.*]] = call target("spirv.VulkanBuffer", [0 x i8], 12, 1) @llvm.spv.resource.handlefrombinding
; CHECK: %[[P:.*]] = call ptr addrspace(11) @llvm.spv.resource.getpointer{{.*}}(target("spirv.VulkanBuffer", [0 x i8], 12, 1) %[[H]], i32 %offset)
; CHECK: %[[V:.*]] = load i32, ptr addrspace(11) %[[P]], align 4
; CHECK: store i32 %[[V]], ptr addrspace(11) %{{.*}}, align 4
; CHECK: ret i32 %[[V]]
define i32 @scalar(i32 %offset) {
  %h = call target("spirv.VulkanBuffer", [0 x i8], 12, 1) @llvm.spv.resource.handlefrombinding(i32 0, i32 3, i32 1, i32 0, ptr @name)
  %v = call i32 @llvm.spv.resource.load.rawbuffer.i32(target("spirv.VulkanBuffer", [0 x i8], 12, 1) %h, i32 %offset, i32 4)
  call void @llvm.spv.resource.store.rawbuffer.i32(target("spirv.VulkanBuffer", [0 x i8], 12, 1) %h, i32 %offset, i32 %v, i32 4)
  ret i32 %v
}

; CHECK-LABEL: define <8 x i32> @vector()
; CHECK: call ptr addrspace(11) @llvm.spv.resource.getpointer{{.*}}(target("spirv.VulkanBuffer", [0 x i8], 12, 1) %{{.*}}, i32 4)
; CHECK: load <8 x i32>, ptr addrspace(11) %{{.*}}, align 4
; CHECK: store <8 x i32> %{{.*}}, ptr addrspace(11) %{{.*}}, align 4
; CHECK: ret <8 x i32>
define <8 x i32> @vector() {
  %h = call target("spirv.VulkanBuffer", [0 x i8], 12, 1) @llvm.spv.resource.handlefrombinding(i32 0, i32 3, i32 1, i32 0, ptr @name)
  %v = call <8 x i32> @llvm.spv.resource.load.rawbuffer.v8i32(target("spirv.VulkanBuffer", [0 x i8], 12, 1) %h, i32 4, i32 4)
  call void @llvm.spv.resource.store.rawbuffer.v8i32(target("spirv.VulkanBuffer", [0 x i8], 12, 1) %h, i32 4, <8 x i32> %v, i32 4)
  ret <8 x i32> %v
}

; The vector only requires the alignment of its 64-bit elements.
; CHECK-LABEL: define <2 x i64> @aligned_64bit_vector(i32 %offset)
; CHECK: load <2 x i64>, ptr addrspace(11) %{{.*}}, align 8
define <2 x i64> @aligned_64bit_vector(i32 %offset) {
  %h = call target("spirv.VulkanBuffer", [0 x i8], 12, 1) @llvm.spv.resource.handlefrombinding(i32 0, i32 3, i32 1, i32 0, ptr @name)
  %v = call <2 x i64> @llvm.spv.resource.load.rawbuffer.v2i64(target("spirv.VulkanBuffer", [0 x i8], 12, 1) %h, i32 %offset, i32 8)
  ret <2 x i64> %v
}
