// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-library -fnative-half-type -finclude-default-header -fsyntax-only -verify=expected,dxil -DSEM=SV_Depth %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-library -fnative-half-type -finclude-default-header -fsyntax-only -verify=expected,dxil -DSEM=SV_DepthLessEqual %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-library -fnative-half-type -finclude-default-header -fsyntax-only -verify=expected,dxil -DSEM=SV_DepthGreaterEqual %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -fnative-half-type -finclude-default-header -fsyntax-only -verify=expected,spirv,spirv16 -DSEM=SV_Depth %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -fnative-half-type -finclude-default-header -fsyntax-only -verify=expected,spirv,spirv16 -DSEM=SV_DepthLessEqual %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -fnative-half-type -finclude-default-header -fsyntax-only -verify=expected,spirv,spirv16 -DSEM=SV_DepthGreaterEqual %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -finclude-default-header -fsyntax-only -verify=expected,spirv -DSEM=SV_Depth %s

// Type, index and exclusivity checks for SV_Depth, SV_DepthLessEqual and
// SV_DepthGreaterEqual. These are independent of the shader stage and IO
// direction, which are covered by depth.stages.hlsl.

#define CONCAT(A, B) A##B
#define INDEXED(A, B) CONCAT(A, B)

// A depth is a single float component.
[shader("pixel")]
float valid_float() : SEM { return 0; }
[shader("pixel")]
float1 valid_vector() : SEM { return 0; }
[shader("pixel")]
float1x1 valid_matrix() : SEM { return 0; }

struct Output {
  float4 c : SV_Target;
  float d : SEM;
};
[shader("pixel")]
Output valid_struct() { return (Output)0; }

// The SPIR-V FragDepth built-in is a 32-bit float, so half is only accepted
// when it is a 32-bit float.
[shader("pixel")]
half half16() : SEM { return 0; }
// spirv16-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 32 bit floating-point type (was 'half')}}

[shader("pixel")]
double bad_double() : SEM { return 0; }
// dxil-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 16 or 32 bit floating-point type (was 'double')}}
// spirv-error-re@-2 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 32 bit floating-point type (was 'double')}}
[shader("pixel")]
int bad_int() : SEM { return 0; }
// dxil-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 16 or 32 bit floating-point type (was 'int')}}
// spirv-error-re@-2 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 32 bit floating-point type (was 'int')}}
[shader("pixel")]
float2 bad_vector() : SEM { return 0; }
// dxil-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 16 or 32 bit floating-point type (was 'float2' (aka 'vector<float, 2>'))}}
// spirv-error-re@-2 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 32 bit floating-point type (was 'float2' (aka 'vector<float, 2>'))}}
[shader("pixel")]
float2x1 bad_matrix() : SEM { return 0; }
// dxil-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 16 or 32 bit floating-point type (was 'float2x1' (aka 'matrix<float, 2, 1>'))}}
// spirv-error-re@-2 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 32 bit floating-point type (was 'float2x1' (aka 'matrix<float, 2, 1>'))}}

// DXIL accepts a one-element array. SPIR-V does not.
struct ArrayOutput {
  float d[1] : SEM;
  // spirv-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' must be a scalar of 32 bit floating-point type (was 'float[1]')}}
};
[shader("pixel")]
ArrayOutput array() { return (ArrayOutput)0; }

// SPIR-V ignores the index of the single FragDepth built-in.
[shader("pixel")]
float index() : INDEXED(SEM, 1) { return 0; }
// dxil-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' does not allow indexing}}

// A pixel has a single depth value, so an entry point has at most one depth
// output.
struct TwoDepths {
  float d : SEM; // expected-note {{previous use is here}}
  float e : INDEXED(SEM, 0); // expected-note {{'e' used here}}
  // expected-error-re@-1 {{semantic index overlap {{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}0}}
};
[shader("pixel")]
TwoDepths same_semantic() { return (TwoDepths)0; }

struct TwoIndexedDepths {
  float d : SEM; // spirv-note {{previous use is here}}
  float e : INDEXED(SEM, 1); // spirv-note {{'e' used here}}
  // dxil-error-re@-1 {{semantic '{{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}' does not allow indexing}}
  // spirv-error-re@-2 {{semantic index overlap {{SV_Depth|SV_DepthLessEqual|SV_DepthGreaterEqual}}0}}
};
[shader("pixel")]
TwoIndexedDepths same_semantic_indexed() { return (TwoIndexedDepths)0; }

struct AllDepths {
  float l : SV_DepthLessEqual; // expected-note 2 {{previous use is here}}
  float d : SV_Depth;
  // expected-error@-1 {{semantics 'SV_DepthLessEqual' and 'SV_Depth' are mutually exclusive in pixel shader outputs}}
  float g : SV_DepthGreaterEqual;
  // expected-error@-1 {{semantics 'SV_DepthLessEqual' and 'SV_DepthGreaterEqual' are mutually exclusive in pixel shader outputs}}
};
[shader("pixel")]
AllDepths different_semantics() { return (AllDepths)0; }

[shader("pixel")]
float param_and_return(out float d : SV_DepthLessEqual) : SV_DepthGreaterEqual {
// expected-error@-1 {{semantics 'SV_DepthGreaterEqual' and 'SV_DepthLessEqual' are mutually exclusive in pixel shader outputs}}
// expected-note@-2 {{previous use is here}}
  d = 0;
  return 0;
}

[shader("pixel")]
float indexed_param_and_return(out float d : SV_DepthLessEqual1) : SV_Depth {
// dxil-error@-1 {{semantic 'SV_DepthLessEqual' does not allow indexing}}
// spirv-error@-2 {{semantics 'SV_Depth' and 'SV_DepthLessEqual' are mutually exclusive in pixel shader outputs}}
// spirv-note@-3 {{previous use is here}}
  d = 0;
  return 0;
}
