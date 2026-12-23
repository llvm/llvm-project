// RUN: %clang_cc1 -triple spirv1.6-unknown-vulkan1.3-compute -finclude-default-header -emit-llvm -O3 -o - %s | FileCheck %s

// On SPIR-V a ray query is referred to by a pointer to the ray query variable.
// After optimization, every reference has been replaced by its variable: there
// are only the variables of the two ray queries that are declared, and the one
// of the static, and no pointers are stored.

// CHECK: @_ZL2SG.rayquery = internal addrspace(10) global target("spirv.RayQueryKHR") poison
static RayQuery<RAY_FLAG_NONE> SG;

RaytracingAccelerationStructure S : register(t0);
RWStructuredBuffer<uint> O : register(u0);

RayDesc MakeRay() {
  RayDesc R = {float3(0, 0, 1), 0.0, float3(0, 0, -1), 100.0};
  return R;
}

uint Status(RayQuery<RAY_FLAG_NONE> Q) { return Q.CommittedStatus(); }

// CHECK-LABEL: define void @main()
// CHECK-COUNT-2: alloca target("spirv.RayQueryKHR")
// CHECK-NOT: alloca
// CHECK-NOT: ptrtoint
// CHECK: call void @llvm.spv.rayquery.initialize.p0.tspirv.AccelerationStructureKHRt(ptr nonnull %[[Q:[a-zA-Z0-9_.]+]], {{.*}}
// CHECK: call void @llvm.spv.rayquery.initialize.p0.tspirv.AccelerationStructureKHRt(ptr nonnull %[[R:[a-zA-Z0-9_.]+]], {{.*}}

// R is used before the assignment, and uses Q afterwards. Passing Q by value
// refers to Q.
// CHECK: call noundef i32 @llvm.spv.rayquery.committed.status.p0(ptr nonnull %[[R]])
// CHECK: call void @llvm.spv.rayquery.initialize.p0.tspirv.AccelerationStructureKHRt(ptr addrspacecast (ptr addrspace(10) @_ZL2SG.rayquery to ptr), {{.*}}
// CHECK: call noundef i32 @llvm.spv.rayquery.committed.status.p0(ptr nonnull %[[Q]])
// The copy of the static refers to the static.
// CHECK: call noundef i32 @llvm.spv.rayquery.committed.status.p0(ptr addrspacecast (ptr addrspace(10) @_ZL2SG.rayquery to ptr))
[numthreads(1, 1, 1)]
void main() {
  RayQuery<RAY_FLAG_NONE> Q, R;
  Q.TraceRayInline(S, 0, 0xFF, MakeRay());
  R.TraceRayInline(S, 0, 0xFF, MakeRay());
  uint Before = R.CommittedStatus();
  R = Q;
  SG.TraceRayInline(S, 0, 0xFF, MakeRay());
  RayQuery<RAY_FLAG_NONE> FromStatic = SG;
  O[0] = Before + R.CommittedStatus() + Status(Q) + FromStatic.CommittedStatus();
}
