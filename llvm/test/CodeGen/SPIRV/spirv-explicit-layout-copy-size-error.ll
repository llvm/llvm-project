; RUN: not llc -O0 -mtriple=spirv1.6-vulkan1.3-library %s -o /dev/null 2>&1 | FileCheck %s

; A memcpy of part of an object cannot become a whole-object load and store.

; CHECK: OpCopyMemory requires the size to match the pointee type size

%struct.S = type { [4 x i32], <4 x float> }
@private = internal addrspace(10) global %struct.S poison
@storage_buffer = internal addrspace(11) global %struct.S poison

define external void @f() {
  call void @llvm.memcpy.p10.p11.i32(ptr addrspace(10) align 16 @private, ptr addrspace(11) align 16 @storage_buffer, i32 16, i1 false)
  ret void
}
