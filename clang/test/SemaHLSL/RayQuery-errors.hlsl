// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.5-compute -finclude-default-header -verify=dxil %s
// RUN: %clang_cc1 -triple spirv1.6-unknown-vulkan1.3-compute -finclude-default-header -verify=spirv %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.4-compute -finclude-default-header -verify=sm64 %s

RaytracingAccelerationStructure Scene : register(t0);

// A ray query can only be a local variable.
RayQuery<RAY_FLAG_NONE> GlobalQuery;
// dxil-error@-1 {{global variable 'GlobalQuery' cannot have a type containing a ray query}}
// spirv-error@-2 {{global variable 'GlobalQuery' cannot have a type containing a ray query}}
// sm64-error@-3 {{global variable 'GlobalQuery' cannot have a type containing a ray query}}

struct Wrapper {
  RayQuery<RAY_FLAG_NONE> Q;
};
Wrapper GlobalWrapper;
// dxil-error@-1 {{global variable 'GlobalWrapper' cannot have a type containing a ray query}}
// spirv-error@-2 {{global variable 'GlobalWrapper' cannot have a type containing a ray query}}
// sm64-error@-3 {{global variable 'GlobalWrapper' cannot have a type containing a ray query}}

// Static storage, copies and by-value parameters are allowed, as in DXC.
static RayQuery<RAY_FLAG_NONE> StaticQuery;

uint Take(RayQuery<RAY_FLAG_NONE> Q) { return 0; }

[numthreads(1, 1, 1)]
void main() {
  RayQuery<RAY_FLAG_NONE> Q;
  RayQuery<RAY_FLAG_NONE> Copy = Q;
  Copy = Q;
  Take(Q);

  // sm64-note@* 3 {{has been marked as being introduced in Shader Model 6.5 here, but the deployment target is Shader Model 6.4}}

  RayDesc Ray = {float3(0, 0, 1), 0.0, float3(0, 0, -1), 100.0};
  Q.TraceRayInline(Scene, RAY_FLAG_NONE, 0xFF, Ray);
  // sm64-error@-1 {{'TraceRayInline' is only available on Shader Model 6.5 or newer}}
  Q.Proceed();
  // sm64-error@-1 {{'Proceed' is only available on Shader Model 6.5 or newer}}
  (void)Q.CommittedStatus();
  // sm64-error@-1 {{'CommittedStatus' is only available on Shader Model 6.5 or newer}}
}
