; RUN: split-file %s %t
; RUN: not llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %t/layout.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=TYPE
; RUN: not llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %t/struct.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=TYPE
; RUN: not llc -O0 -mtriple=spirv-unknown-vulkan1.3-vertex %t/size.ll -o /dev/null 2>&1 | FileCheck %s --check-prefix=SIZE

; A memcpy between a signed interface variable and unsigned memory is allowed
; only when the types differ in nothing but signedness. Other memcpys between
; distinct types still need OpCopyLogical (#139897).

; TYPE: OpCopyMemory requires operands to have the same type
; SIZE: OpCopyMemory requires the size to match the pointee type size

;--- layout.ll
; One LLVM type, but the StorageBuffer struct has an explicit layout.
%S = type { i32, i32 }
@.str = private unnamed_addr constant [4 x i8] c"Buf\00", align 1

define void @main() #0 {
  %tmp = alloca %S, align 4
  %h = call target("spirv.VulkanBuffer", [0 x %S], 12, 0) @llvm.spv.resource.handlefrombinding(i32 0, i32 0, i32 1, i32 0, ptr @.str)
  %buf = call ptr addrspace(11) @llvm.spv.resource.getpointer(target("spirv.VulkanBuffer", [0 x %S], 12, 0) %h, i32 0)
  call void @llvm.memcpy.p0.p11.i32(ptr align 4 %tmp, ptr addrspace(11) align 4 %buf, i32 8, i1 false)
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }

;--- struct.ll
; A signed variable, but a different LLVM type of the same size.
@in_a = external hidden thread_local addrspace(7) externally_initialized constant [2 x i32], !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}

define void @main() #0 {
  %tmp = alloca { i32, i32 }, align 4
  call void @llvm.memcpy.p0.p7.i32(ptr align 4 %tmp, ptr addrspace(7) align 4 @in_a, i32 8, i1 false)
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }

;--- size.ll
@in_a = external hidden thread_local addrspace(7) externally_initialized constant [2 x i32], !spirv.Decorations !{!{i32 30, i32 0}}, !spirv.signed !{}

define void @main() #0 {
  %tmp = alloca [2 x i32], align 4
  call void @llvm.memcpy.p0.p7.i32(ptr align 4 %tmp, ptr addrspace(7) align 4 @in_a, i32 4, i1 false)
  ret void
}

attributes #0 = { "hlsl.shader"="vertex" }
