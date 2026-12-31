; RUN: llc -O0 -verify-machineinstrs -mtriple=spirv-unknown-vulkan1.3-compute %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; Copy a StorageBuffer element into a Function variable and back, as HLSL does
; for `S s = buf[i]; ...; buf[i] = s;`.

%struct.T = type { i32, <3 x float> }
%struct.S = type { [4 x %struct.T] }
@.str = private unnamed_addr constant [4 x i8] c"buf\00", align 1
@.str.2 = private unnamed_addr constant [5 x i8] c"buf2\00", align 1

; CHECK: OpFunction %[[#]] None
define void @main() #0 {
entry:
; CHECK: %[[#a:]] = OpVariable %[[#]] Function
  %a = alloca %struct.S, align 4
  %h = tail call target("spirv.VulkanBuffer", [0 x %struct.S], 12, 1) @llvm.spv.resource.handlefrombinding(i32 0, i32 0, i32 1, i32 0, ptr nonnull @.str)
; CHECK: %[[#ptr:]] = OpAccessChain
  %ptr = tail call ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x %struct.S], 12, 1) %h, i32 3)
; CHECK-NEXT: %[[#ld:]] = OpLoad %[[#]] %[[#ptr]]
; CHECK-NEXT: %[[#cp:]] = OpCopyLogical %[[#]] %[[#ld]]
; CHECK-NEXT: OpStore %[[#a]] %[[#cp]]
  call void @llvm.memcpy.p0.p11.i32(ptr align 4 %a, ptr addrspace(11) align 4 %ptr, i32 64, i1 false)
  %g = getelementptr inbounds %struct.S, ptr %a, i32 0, i32 0, i32 1, i32 0
  store i32 7, ptr %g
; CHECK: %[[#ld2:]] = OpLoad %[[#]] %[[#a]]
; CHECK-NEXT: %[[#cp2:]] = OpCopyLogical %[[#]] %[[#ld2]]
; CHECK-NEXT: OpStore %[[#ptr]] %[[#cp2]]
  call void @llvm.memcpy.p11.p0.i32(ptr addrspace(11) align 4 %ptr, ptr align 4 %a, i32 64, i1 false)
; A copy between two StorageBuffer resources needs no OpCopyLogical.
; CHECK: %[[#ptr2:]] = OpAccessChain
; CHECK-NOT: OpCopyLogical
; CHECK: OpCopyMemory %[[#ptr]] %[[#ptr2]]
  %h2 = tail call target("spirv.VulkanBuffer", [0 x %struct.S], 12, 0) @llvm.spv.resource.handlefrombinding(i32 0, i32 1, i32 1, i32 0, ptr nonnull @.str.2)
  %ptr2 = tail call ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x %struct.S], 12, 0) %h2, i32 1)
  call void @llvm.memcpy.p11.p11.i32(ptr addrspace(11) align 4 %ptr, ptr addrspace(11) align 4 %ptr2, i32 64, i1 false)
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="1,1,1" }
