; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_KHR_ray_query %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_KHR_ray_query %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; Front ends refer to a ray query by a pointer to its variable, as a ray query
; cannot be copied. The pointers are replaced by the variable, so there is only
; one variable, which every reference uses.

; CHECK-DAG: [[RQTY:%[0-9]+]] = OpTypeRayQueryKHR
; CHECK-DAG: [[RQPTR:%[0-9]+]] = OpTypePointer Function [[RQTY]]
; CHECK: [[Q:%[0-9]+]] = OpVariable [[RQPTR]] Function
; CHECK-NOT: OpVariable
; CHECK: OpRayQueryProceedKHR {{.*}} [[Q]]
; CHECK: OpRayQueryProceedKHR {{.*}} [[Q]]

%class.RayQuery = type { ptr }

define void @main() #0 {
entry:
  %obj = alloca target("spirv.RayQueryKHR"), align 4
  %q = alloca %class.RayQuery, align 4
  %copy = alloca %class.RayQuery, align 4
  store ptr %obj, ptr %q, align 4
  %p0 = load ptr, ptr %q, align 4
  %r0 = call i1 @llvm.spv.rayquery.proceed.p0(ptr %p0)
  ; A copy copies the reference.
  %p1 = load ptr, ptr %q, align 4
  store ptr %p1, ptr %copy, align 4
  %p2 = load ptr, ptr %copy, align 4
  %r1 = call i1 @llvm.spv.rayquery.proceed.p0(ptr %p2)
  ret void
}
declare i1 @llvm.spv.rayquery.proceed.p0(ptr)
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="1,1,1" }
