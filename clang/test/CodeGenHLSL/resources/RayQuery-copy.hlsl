// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.5-compute -finclude-default-header -emit-llvm -disable-llvm-passes -O0 -o - %s | FileCheck %s --check-prefixes=CHECK,DXIL
// RUN: %clang_cc1 -triple spirv1.6-unknown-vulkan1.3-compute -finclude-default-header -emit-llvm -disable-llvm-passes -O0 -o - %s | FileCheck %s --check-prefixes=CHECK,SPIRV

// A ray query is referred to by a handle, so a copy refers to the same ray
// query on every target. On SPIR-V the handle is a pointer to the ray query
// variable. A static ray query has a variable of its own, and the pointer to it
// is constant, so that the optimizer replaces the pointer with the variable.

// DXIL: @_ZL2SG = internal global %"class.hlsl::RayQuery" zeroinitializer
// SPIRV: @_ZL2SG.rayquery = internal addrspace(10) global target("spirv.RayQueryKHR") poison
// SPIRV: @_ZL2SG = internal addrspace(10) global %"class.hlsl::RayQuery" { ptr addrspacecast (ptr addrspace(10) @_ZL2SG.rayquery to ptr) }
static RayQuery<RAY_FLAG_NONE> SG;

uint Take(RayQuery<RAY_FLAG_NONE> Q) { return Q.CommittedStatus(); }

// CHECK: define internal {{(spir_func )?}}void @_Z4mainv()
[numthreads(1, 1, 1)]
void main() {
  // CHECK: %Q = alloca %"class.hlsl::RayQuery"
  // CHECK: %Copy = alloca %"class.hlsl::RayQuery"
  // CHECK: %Other = alloca %"class.hlsl::RayQuery"
  // CHECK: %agg.tmp = alloca %"class.hlsl::RayQuery"
  RayQuery<RAY_FLAG_NONE> Q;
  RayQuery<RAY_FLAG_NONE> Copy = Q;
  RayQuery<RAY_FLAG_NONE> Other;
  Other = Q;
  Take(Q);
  Take(SG);
}
