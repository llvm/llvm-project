; RUN: not llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute %s -o %t.spvt 2>&1 | FileCheck %s --check-prefix=CHECK-ERROR
; RUN: llc -verify-machineinstrs -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_KHR_ray_query %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute --spirv-ext=+SPV_KHR_ray_query %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK-ERROR: LLVM ERROR: Ray query instructions and types require the following SPIR-V extension: SPV_KHR_ray_query

; CHECK-DAG: OpCapability RayQueryKHR
; CHECK-DAG: OpExtension "SPV_KHR_ray_query"
; CHECK-DAG: OpDecorate [[AS:%[0-9]+]] DescriptorSet 0
; CHECK-DAG: OpDecorate [[AS]] Binding 0
; CHECK-DAG: [[ASTY:%[0-9]+]] = OpTypeAccelerationStructureKHR
; CHECK-DAG: [[RQTY:%[0-9]+]] = OpTypeRayQueryKHR
; CHECK-DAG: [[RQPTR:%[0-9]+]] = OpTypePointer Function [[RQTY]]
; CHECK-DAG: [[UINT:%[0-9]+]] = OpTypeInt 32 0
; CHECK-DAG: [[BOOL:%[0-9]+]] = OpTypeBool
; CHECK-DAG: [[ONE:%[0-9]+]] = OpConstant [[UINT]] 1
; CHECK-DAG: [[AS]] = OpVariable {{.*}} UniformConstant

define void @main() #0 {
entry:
  %q = alloca target("spirv.RayQueryKHR"), align 4
  %as = call target("spirv.AccelerationStructureKHR") @llvm.spv.resource.handlefrombinding.tspirv.AccelerationStructureKHRt(i32 0, i32 0, i32 1, i32 0, ptr null)
  call void @llvm.spv.rayquery.initialize.p0.tspirv.AccelerationStructureKHRt(ptr %q, target("spirv.AccelerationStructureKHR") %as, i32 0, i32 255, <3 x float> <float 0.0, float 0.0, float 1.0>, float 0.0, <3 x float> <float 0.0, float 0.0, float -1.0>, float 100.0)
  %p = call i1 @llvm.spv.rayquery.proceed.p0(ptr %q)
  %s = call i32 @llvm.spv.rayquery.committed.status.p0(ptr %q)
  ret void
}
; CHECK: [[Q:%[0-9]+]] = OpVariable [[RQPTR]] Function
; CHECK: [[LOADED:%[0-9]+]] = OpLoad [[ASTY]] [[AS]]
; CHECK: OpRayQueryInitializeKHR [[Q]] [[LOADED]]
; CHECK: OpRayQueryProceedKHR [[BOOL]] [[Q]]
; CHECK: OpRayQueryGetIntersectionTypeKHR [[UINT]] [[Q]] [[ONE]]

attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="1,1,1" }
