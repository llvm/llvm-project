; RUN: not llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_KHR_ray_query %s -o - 2>&1 | FileCheck %s

; A ray query can only be used in place. A reference that can be one of
; several ray queries cannot be expressed.

; CHECK: LLVM ERROR: unsupported use of a ray query: it can only be used in place, by ray query operations

define void @main(i1 %c) #0 {
entry:
  %a = alloca target("spirv.RayQueryKHR"), align 4
  %b = alloca target("spirv.RayQueryKHR"), align 4
  %p = select i1 %c, ptr %a, ptr %b
  %r = call i1 @llvm.spv.rayquery.proceed.p0(ptr %p)
  ret void
}
declare i1 @llvm.spv.rayquery.proceed.p0(ptr)
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="1,1,1" }
