; RUN: not llc -O0 -mtriple=spirv1.6-vulkan1.3-library %s -o /dev/null 2>&1 | FileCheck %s

; CHECK: OpCopyMemory requires a constant size

%struct.S = type { i32, float }
@private = internal addrspace(10) global %struct.S poison
@storage_buffer = internal addrspace(11) global %struct.S poison

define external void @f(i32 %n) {
  call void @llvm.memcpy.p10.p11.i32(ptr addrspace(10) align 4 @private, ptr addrspace(11) align 4 @storage_buffer, i32 %n, i1 false)
  ret void
}
