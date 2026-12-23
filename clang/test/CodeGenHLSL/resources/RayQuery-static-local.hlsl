// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.5-compute -finclude-default-header -emit-llvm -disable-llvm-passes -O0 -o - %s | FileCheck %s --check-prefixes=CHECK,DXIL
// RUN: %clang_cc1 -triple spirv1.6-unknown-vulkan1.3-compute -finclude-default-header -emit-llvm -disable-llvm-passes -O0 -o - %s | FileCheck %s --check-prefixes=CHECK,SPIRV

// A static ray query in a function is a variable that the class refers to on
// SPIR-V, as a global one is, and is not initialized by a guarded constructor.

// DXIL: @_ZZ4mainvE2SQ = internal global %"class.hlsl::RayQuery" zeroinitializer
// SPIRV: @_ZZ4mainvE2SQ = internal addrspace(10) global %"class.hlsl::RayQuery" { ptr addrspacecast (ptr addrspace(10) @_ZZ4mainvE2SQ.rayquery to ptr) }
// SPIRV: @_ZZ4mainvE2SQ.rayquery = internal addrspace(10) global target("spirv.RayQueryKHR") poison

RaytracingAccelerationStructure S : register(t0);
RWStructuredBuffer<uint> O : register(u0);

// CHECK: define internal {{(spir_func )?}}void @_Z4mainv()
// SPIRV-NOT: __cxa_guard
[numthreads(1, 1, 1)]
void main() {
  static RayQuery<RAY_FLAG_NONE> SQ;
  RayDesc Ray = {float3(0, 0, 1), 0.0, float3(0, 0, -1), 100.0};
  SQ.TraceRayInline(S, RAY_FLAG_NONE, 0xFF, Ray);
  O[0] = SQ.CommittedStatus();
}
