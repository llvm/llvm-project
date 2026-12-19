// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-library -finclude-default-header -x hlsl -verify -DSEM=SV_Depth -o - %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-library -finclude-default-header -x hlsl -verify -DSEM=SV_DepthLessEqual -o - %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-library -finclude-default-header -x hlsl -verify -DSEM=SV_DepthGreaterEqual -o - %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -finclude-default-header -x hlsl -verify -DSEM=SV_Depth -o - %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -finclude-default-header -x hlsl -verify -DSEM=SV_DepthLessEqual -o - %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -finclude-default-header -x hlsl -verify -DSEM=SV_DepthGreaterEqual -o - %s

// Stage and IO direction checks for SV_Depth, SV_DepthLessEqual and
// SV_DepthGreaterEqual: only a pixel output. Type and index checks are covered
// by depth.ps.hlsl.

struct PSOut {
  float4 c : SV_Target;
  float d : SEM;
};

[shader("pixel")]
PSOut ok_ps_out() { return (PSOut)0; }

[shader("pixel")]
void bad_ps_in(float d : SEM) {}
// expected-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' is not supported in pixel shader inputs}}

[shader("vertex")]
float bad_vs_out() : SEM { return 0; }
// expected-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' is not supported in vertex shader outputs}}

[shader("compute")]
[numthreads(1, 1, 1)]
void bad_cs_in(float d : SEM) {}
// expected-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' is not supported in compute shader inputs}}
