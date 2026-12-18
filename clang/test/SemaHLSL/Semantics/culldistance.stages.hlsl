// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-library -finclude-default-header -verify -o - %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -finclude-default-header -verify -o - %s

// Stage and IO direction checks for SV_CullDistance: a vertex output and a
// pixel input. Type, index and interpolation checks are covered by
// culldistance.vs-ps.hlsl.

struct VSOut {
  float4 p : SV_Position;
  float c : SV_CullDistance;
};

[shader("vertex")]
VSOut ok_vs_out() { return (VSOut)0; }

// The cull distance can be the only vertex output, without SV_Position.
[shader("vertex")]
float ok_vs_out_only(float c : C) : SV_CullDistance { return c; }

[shader("pixel")]
float4 ok_ps_in(float c : SV_CullDistance) : SV_Target {
  return float4(c, 0, 0, 1);
}

// A vertex input with this name is an arbitrary semantic, so any type works.
[shader("vertex")]
float4 ok_vs_in_arbitrary(uint4 c : SV_CullDistance) : SV_Position {
  return (float4)c;
}

[shader("pixel")]
float bad_ps_out() : SV_CullDistance { return 0; }
// expected-error@-1 {{semantic 'SV_CullDistance' is not supported in pixel shader outputs}}

[shader("compute")]
[numthreads(1, 1, 1)]
void bad_cs_in(float c : SV_CullDistance) {}
// expected-error@-1 {{semantic 'SV_CullDistance' is not supported in compute shader inputs}}
