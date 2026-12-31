; RUN: not llc -O0 -mtriple=spirv1.6-vulkan1.3-library %s -o /dev/null 2>&1 | FileCheck %s

; Only a memcpy between types that differ in nothing but explicit layout can
; become an OpCopyLogical.

; CHECK: OpCopyMemory requires operands to have logically matching types

@private = internal addrspace(10) global { float, i32 } poison
@storage_buffer = internal addrspace(11) global { i32, float } poison

define external void @f() {
  call void @llvm.memcpy.p10.p11.i32(ptr addrspace(10) align 4 @private, ptr addrspace(11) align 4 @storage_buffer, i32 8, i1 false)
  ret void
}
