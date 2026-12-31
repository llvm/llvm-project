; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv1.6-vulkan1.3-library %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-vulkan1.3-library %s -o - -filetype=obj | spirv-val %}

@.str.scalarblock = private unnamed_addr constant [12 x i8] c"ScalarBlock\00", align 1
@.str.buffervar = private unnamed_addr constant [10 x i8] c"BufferVar\00", align 1
@.str.arraybuffervar = private unnamed_addr constant [15 x i8] c"ArrayBufferVar\00", align 1


; CHECK-DAG: OpName %[[#ScalarBlock_var:]] "ScalarBlock"
; CHECK-DAG: OpName %[[#buffer_var:]] "BufferVar"
; CHECK-DAG: OpName %[[#array_buffer_var:]] "ArrayBufferVar"

; CHECK-DAG: OpMemberDecorate %[[#ScalarBlock:]] 0 Offset 0
; CHECK-DAG: OpDecorate %[[#ScalarBlock]] Block
; CHECK-DAG: OpMemberDecorate %[[#ScalarBlock]] 0 NonWritable
; CHECK-DAG: OpMemberDecorate %[[#T_explicit:]] 0 Offset 0
; CHECK-DAG: OpMemberDecorate %[[#T_explicit]] 1 Offset 4
; CHECK-DAG: OpDecorate %[[#T_array_explicit:]] ArrayStride 16
; CHECK-DAG: OpMemberDecorate %[[#S_explicit:]] 0 Offset 0
; CHECK-DAG: OpDecorate %[[#S_array_explicit:]] ArrayStride 160
; CHECK-DAG: OpMemberDecorate %[[#block:]] 0 Offset 0
; CHECK-DAG: OpDecorate %[[#block]] Block
; CHECK-DAG: OpMemberDecorate %[[#block]] 0 NonWritable

; CHECK-DAG: %[[#float:]] = OpTypeFloat 32
; CHECK-DAG: %[[#v3f:]] = OpTypeVector %[[#float]] 3
; CHECK-DAG: %[[#uint:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#T:]] = OpTypeStruct %[[#uint]] %[[#v3f]]
; CHECK-DAG: %[[#T_explicit]] = OpTypeStruct %[[#uint]] %[[#v3f]]
%struct.T = type { i32, <3 x float> }

; CHECK-DAG: %[[#zero:]] = OpConstant %[[#uint]] 0{{$}}
; CHECK-DAG: %[[#one:]] = OpConstant %[[#uint]] 1{{$}}
; CHECK-DAG: %[[#ten:]] = OpConstant %[[#uint]] 10
; CHECK-DAG: %[[#T_array:]] = OpTypeArray %[[#T]] %[[#ten]]
; CHECK-DAG: %[[#S:]] = OpTypeStruct %[[#T_array]]
; CHECK-DAG: %[[#T_array_explicit]] = OpTypeArray %[[#T_explicit]] %[[#ten]]
; CHECK-DAG: %[[#S_explicit]] = OpTypeStruct %[[#T_array_explicit]]
%struct.S = type { [10 x %struct.T] }

; CHECK-DAG: %[[#private_S_ptr:]] = OpTypePointer Private %[[#S]]
; CHECK-DAG: %[[#private_var:]] = OpVariable %[[#private_S_ptr]] Private
@private = internal addrspace(10) global %struct.S poison

; CHECK-DAG: %[[#storagebuffer_S_ptr:]] = OpTypePointer StorageBuffer %[[#S_explicit]]
; CHECK-DAG: %[[#storage_buffer:]] = OpVariable %[[#storagebuffer_S_ptr]] StorageBuffer
@storage_buffer = internal addrspace(11) global %struct.S poison

; CHECK-DAG: %[[#storagebuffer_int_ptr:]] = OpTypePointer StorageBuffer %[[#uint]]
; CHECK-DAG: %[[#ScalarBlock_array:]] = OpTypeRuntimeArray %[[#uint]]
; CHECK-DAG: %[[#ScalarBlock]] = OpTypeStruct %[[#ScalarBlock_array]]
; CHECK-DAG: %[[#ScalarBlock_ptr:]] = OpTypePointer StorageBuffer %[[#ScalarBlock]]
; CHECK-DAG: %[[#ScalarBlock_var]] = OpVariable %[[#ScalarBlock_ptr]] StorageBuffer


; CHECK-DAG: %[[#S_array_explicit]] = OpTypeRuntimeArray %[[#S_explicit]]
; CHECK-DAG: %[[#block]] = OpTypeStruct %[[#S_array_explicit]]
; CHECK-DAG: %[[#buffer_ptr:]] = OpTypePointer StorageBuffer %[[#block]]
; CHECK-DAG: %[[#buffer_var]] = OpVariable %[[#buffer_ptr]] StorageBuffer

; CHECK-DAG: %[[#array_buffer:]] = OpTypeArray %[[#block]] %[[#ten]]
; CHECK-DAG: %[[#array_buffer_ptr:]] = OpTypePointer StorageBuffer %[[#array_buffer]]
; CHECK-DAG: %[[#array_buffer_var]] = OpVariable %[[#array_buffer_ptr]] StorageBuffer

; CHECK: OpFunction %[[#uint]] None
define external i32 @scalar_vulkan_buffer_load() {
; CHECK-NEXT: OpLabel
entry:
; CHECK: %[[#handle:]] = OpCopyObject %[[#ScalarBlock_ptr]] %[[#ScalarBlock_var]]
  %handle = tail call target("spirv.VulkanBuffer", [0 x i32], 12, 0) @llvm.spv.resource.handlefrombinding(i32 0, i32 0, i32 1, i32 0, ptr nonnull @.str.scalarblock)

; CHECK-NEXT: %[[#ptr:]] = OpAccessChain %[[#storagebuffer_int_ptr]] %[[#handle]] %[[#zero]] %[[#one]]
  %0 = tail call noundef nonnull align 4 dereferenceable(4) ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x i32], 12, 0) %handle, i32 1)

; CHECK-NEXT: %[[#ld:]] = OpLoad %[[#uint]] %[[#ptr]]
  %1 = load i32, ptr addrspace(11) %0, align 4

; CHECK-NEXT: OpReturnValue %[[#ld]]
  ret i32 %1

; CHECK-NEXT: OpFunctionEnd
}

; CHECK: OpFunction %[[#]] None
define external void @storage_buffer_store() {
; CHECK-NEXT: OpLabel
entry:
; CHECK: %[[#ld:]] = OpLoad %[[#S]] %[[#private_var]]
; CHECK-NEXT: %[[#copy:]] = OpCopyLogical %[[#S_explicit]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#storage_buffer]] %[[#copy]]
  %1 = load %struct.S, ptr addrspace(10) @private, align 4
  store %struct.S %1, ptr addrspace(11) @storage_buffer, align 4
  ret void
}

; OpCopyMemory requires identical types, so memcpy loads and stores instead.
; CHECK: OpFunction %[[#]] None
define external void @storage_buffer_memcpy() {
; CHECK-NEXT: OpLabel
entry:
; CHECK: %[[#ld:]] = OpLoad %[[#S_explicit]] %[[#storage_buffer]]
; CHECK-NEXT: %[[#copy:]] = OpCopyLogical %[[#S]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#private_var]] %[[#copy]]
  call void @llvm.memcpy.p10.p11.i32(ptr addrspace(10) align 4 @private, ptr addrspace(11) align 4 @storage_buffer, i32 160, i1 false)
; CHECK: %[[#ld:]] = OpLoad %[[#S]] %[[#private_var]]
; CHECK-NEXT: %[[#copy:]] = OpCopyLogical %[[#S_explicit]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#storage_buffer]] %[[#copy]]
  call void @llvm.memcpy.p11.p10.i32(ptr addrspace(11) align 4 @storage_buffer, ptr addrspace(10) align 4 @private, i32 160, i1 false)
  ret void
}

; CHECK: OpFunction %[[#S]] None
define external %struct.S @private_load() {
; CHECK-NEXT: OpLabel
entry:

; CHECK: %[[#ld:]] = OpLoad %[[#S]] %[[#private_var]]
  %1 = load %struct.S, ptr addrspace(10) @private, align 4

; CHECK-NEXT: OpReturnValue %[[#ld]]
  ret %struct.S %1

; CHECK-NEXT: OpFunctionEnd
}

; CHECK: OpFunction %[[#S]] None
define external %struct.S @storage_buffer_load() {
; CHECK-NEXT: OpLabel
entry:

; CHECK: %[[#ld:]] = OpLoad %[[#S_explicit]] %[[#storage_buffer]]
; CHECK-NEXT: %[[#copy:]] = OpCopyLogical %[[#S]] %[[#ld]]
  %1 = load %struct.S, ptr addrspace(11) @storage_buffer, align 4

; CHECK-NEXT: OpReturnValue %[[#copy]]
  ret %struct.S %1

; CHECK-NEXT: OpFunctionEnd
}

; CHECK: OpFunction %[[#S]] None
define external %struct.S @vulkan_buffer_load() {
; CHECK-NEXT: OpLabel
entry:
; CHECK: %[[#handle:]] = OpCopyObject %[[#buffer_ptr]] %[[#buffer_var]]
  %handle = tail call target("spirv.VulkanBuffer", [0 x %struct.S], 12, 0) @llvm.spv.resource.handlefrombinding(i32 0, i32 0, i32 1, i32 0, ptr nonnull @.str.buffervar)

; CHECK-NEXT: %[[#ptr:]] = OpAccessChain %[[#storagebuffer_S_ptr]] %[[#handle]] %[[#zero]] %[[#one]]
  %0 = tail call noundef nonnull align 4 dereferenceable(4) ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x %struct.S], 12, 0) %handle, i32 1)

; CHECK-NEXT: %[[#ld:]] = OpLoad %[[#S_explicit]] %[[#ptr]]
; CHECK-NEXT: %[[#copy:]] = OpCopyLogical %[[#S]] %[[#ld]]
  %1 = load %struct.S, ptr addrspace(11) %0, align 4

; CHECK-NEXT: OpReturnValue %[[#copy]]
  ret %struct.S %1

; CHECK-NEXT: OpFunctionEnd
}

; CHECK: OpFunction %[[#S]] None
define external %struct.S @array_of_vulkan_buffers_load() {
; CHECK-NEXT: OpLabel
entry:
; CHECK: %[[#h:]] = OpAccessChain %[[#buffer_ptr]] %[[#array_buffer_var]] %[[#one]]
; CHECK: %[[#handle:]] = OpCopyObject %[[#buffer_ptr]] %[[#h]]
  %handle = tail call target("spirv.VulkanBuffer", [0 x %struct.S], 12, 0) @llvm.spv.resource.handlefrombinding(i32 0, i32 0, i32 10, i32 1, ptr nonnull @.str.arraybuffervar)

; CHECK-NEXT: %[[#ptr:]] = OpAccessChain %[[#storagebuffer_S_ptr]] %[[#handle]] %[[#zero]] %[[#one]]
  %0 = tail call noundef nonnull align 4 dereferenceable(4) ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x %struct.S], 12, 0) %handle, i32 1)

; CHECK-NEXT: %[[#ld:]] = OpLoad %[[#S_explicit]] %[[#ptr]]
; CHECK-NEXT: %[[#copy:]] = OpCopyLogical %[[#S]] %[[#ld]]
  %1 = load %struct.S, ptr addrspace(11) %0, align 4

; CHECK-NEXT: OpReturnValue %[[#copy]]
  ret %struct.S %1

; CHECK-NEXT: OpFunctionEnd
}
