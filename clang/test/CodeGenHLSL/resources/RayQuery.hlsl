// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.5-compute -finclude-default-header -emit-llvm -disable-llvm-passes -O0 -o - %s | llvm-cxxfilt | FileCheck %s --check-prefixes=CHECK,DXIL
// RUN: %clang_cc1 -triple spirv1.6-unknown-vulkan1.3-compute -finclude-default-header -emit-llvm -disable-llvm-passes -O0 -o - %s | llvm-cxxfilt | FileCheck %s --check-prefixes=CHECK,SPIRV

RaytracingAccelerationStructure Scene : register(t0);
RWStructuredBuffer<uint> Output : register(u0);

// DXIL: %"class.hlsl::RaytracingAccelerationStructure" = type { target("dx.RTAS") }
// DXIL: %"class.hlsl::RayQuery" = type { i32 }
// SPIRV: %"class.hlsl::RaytracingAccelerationStructure" = type { target("spirv.AccelerationStructureKHR") }
// A ray query is referred to by a pointer to the ray query object.
// SPIRV: %"class.hlsl::RayQuery" = type { ptr }

// CHECK: @Scene = internal global %"class.hlsl::RaytracingAccelerationStructure" poison

// CHECK: define {{.*}} void @main()
[numthreads(1, 1, 1)]
void main() {
  RayDesc Ray;
  Ray.Origin = float3(0, 0, 1);
  Ray.Direction = float3(0, 0, -1);
  Ray.TMin = 0.0;
  Ray.TMax = 100.0;
  // CHECK: %Q = alloca %"class.hlsl::RayQuery"
  RayQuery<RAY_FLAG_CULL_OPAQUE> Q;
  Q.TraceRayInline(Scene, RAY_FLAG_NONE, 0xFF, Ray);
  Q.Proceed();
  Output[0] = Q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 1 : 0;
}

// The method bodies are emitted on first use, in no particular order.

// CHECK-LABEL: define {{.*}} void @hlsl::RayQuery<64u>::TraceRayInline(
// DXIL: call void @llvm.dx.rayquery.trace.ray.inline.tdx.RTASt(i32 %{{.*}}, target("dx.RTAS") %{{.*}}, i32 %{{.*}}, i32 %{{.*}}, float %{{.*}}, float %{{.*}}, float %{{.*}}, float %{{.*}}, float %{{.*}}, float %{{.*}}, float %{{.*}}, float %{{.*}})
// The template flags are ORed into the ray flags on SPIR-V.
// SPIRV: [[FLAGS:%.*]] = or i32 64, %{{.*}}
// SPIRV: call void @llvm.spv.rayquery.initialize.p0.tspirv.AccelerationStructureKHRt(ptr %{{.*}}, target("spirv.AccelerationStructureKHR") %{{.*}}, i32 [[FLAGS]], i32 %{{.*}}, <3 x float> %{{.*}}, float %{{.*}}, <3 x float> %{{.*}}, float %{{.*}})

// CHECK-LABEL: define {{.*}} i1 @hlsl::RayQuery<64u>::Proceed()
// DXIL: call i1 @llvm.dx.rayquery.proceed(i32 %{{.*}})
// SPIRV: call i1 @llvm.spv.rayquery.proceed.p0(ptr %{{.*}})

// CHECK-LABEL: define {{.*}} i32 @hlsl::RayQuery<64u>::CommittedStatus()
// DXIL: call i32 @llvm.dx.rayquery.committed.status(i32 %{{.*}})
// SPIRV: call i32 @llvm.spv.rayquery.committed.status.p0(ptr %{{.*}})

// The base object constructor, emitted last, allocates the ray query with the
// template flags. On SPIR-V the ray query is a variable, which becomes a
// variable of the function that the constructor is inlined into.
// CHECK-LABEL: define {{.*}} void @hlsl::RayQuery<64u>::RayQuery()
// DXIL: call i32 @llvm.dx.rayquery.allocate(i32 64)
// SPIRV: %rayquery = alloca target("spirv.RayQueryKHR")
// SPIRV-NOT: rayquery.allocate
