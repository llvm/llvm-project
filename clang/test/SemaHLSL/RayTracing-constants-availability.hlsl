// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.5-compute -finclude-default-header -fhlsl-strict-availability -verify=sm65 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.9-compute -finclude-default-header -fhlsl-strict-availability -verify=sm69 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.10-compute -finclude-default-header -fhlsl-strict-availability -verify=sm610 %s

// sm610-no-diagnostics

// sm65-note@* 3 {{has been marked as being introduced in Shader Model}}
// sm69-note@* {{has been marked as being introduced in Shader Model 6.10 here}}

RWStructuredBuffer<uint> O : register(u0);

[numthreads(1, 1, 1)]
void main() {
  // Constants that are available in every shader model with ray queries.
  O[0] = RAY_FLAG_NONE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
  O[0] = COMMITTED_NOTHING | COMMITTED_TRIANGLE_HIT;

  O[0] = RAY_FLAG_FORCE_OMM_2_STATE;
  // sm65-error@-1 {{'RAY_FLAG_FORCE_OMM_2_STATE' is only available on Shader Model 6.9 or newer}}
  O[0] = RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS;
  // sm65-error@-1 {{'RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS' is only available on Shader Model 6.9 or newer}}
  O[0] = RAYQUERY_FLAG_ALLOW_CLUSTERED_GEOMETRY;
  // sm65-error@-1 {{'RAYQUERY_FLAG_ALLOW_CLUSTERED_GEOMETRY' is only available on Shader Model 6.10 or newer}}
  // sm69-error@-2 {{'RAYQUERY_FLAG_ALLOW_CLUSTERED_GEOMETRY' is only available on Shader Model 6.10 or newer}}
}
