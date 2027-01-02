// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-library -finclude-default-header -fsyntax-only -verify=expected,dxil %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -finclude-default-header -fsyntax-only -verify=expected,spirv %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.2-library -fnative-half-type -fnative-int16-type -finclude-default-header -fsyntax-only -verify=expected,dxil %s
// RUN: %clang_cc1 -triple spirv-pc-vulkan1.3-library -fnative-half-type -fnative-int16-type -finclude-default-header -fsyntax-only -verify=expected,spirv %s

// Type, index and interpolation checks for SV_CullDistance on vertex outputs
// and pixel inputs. These are independent of the shader stage and IO direction,
// which are covered by culldistance.stages.hlsl.

// Scalars, vectors of up to four components and arrays of these are allowed,
// with any semantic index.
struct VSOut {
  float4 p : SV_Position;
  float c0 : SV_CullDistance0;
  float3 c1 : sv_culldistance1;
  float2 c2[2] : SV_CullDistance2;
};
[shader("vertex")]
VSOut vertex_output() { return (VSOut)0; }
[shader("pixel")]
void pixel_input(float4 c : SV_CullDistance7) {}

// Interpolation modifiers are allowed on the pixel input.
[shader("pixel")]
void interpolation(noperspective centroid float c : SV_CullDistance) {}

// DXIL accepts half, with or without native 16-bit types. SPIR-V requires
// 32-bit floats and rejects half in both cases.
[shader("pixel")]
void half_input(half2 c : SV_CullDistance) {}
// spirv-error@-1 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 32 bit floating-point type (was 'half2' (aka 'vector<half, 2>'))}}

[shader("pixel")]
void bad_double(double c : SV_CullDistance) {}
// dxil-error@-1 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 16 or 32 bit floating-point type (was 'double')}}
// spirv-error@-2 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 32 bit floating-point type (was 'double')}}
[shader("pixel")]
void bad_int(int c : SV_CullDistance) {}
// dxil-error@-1 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 16 or 32 bit floating-point type (was 'int')}}
// spirv-error@-2 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 32 bit floating-point type (was 'int')}}
[shader("pixel")]
void bad_bool(bool c : SV_CullDistance) {}
// dxil-error@-1 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 16 or 32 bit floating-point type (was 'bool')}}
// spirv-error@-2 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 32 bit floating-point type (was 'bool')}}
[shader("vertex")]
float2x2 bad_matrix() : SV_CullDistance { return 0; }
// dxil-error@-1 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 16 or 32 bit floating-point type (was 'float2x2' (aka 'matrix<float, 2, 2>'))}}
// spirv-error@-2 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 32 bit floating-point type (was 'float2x2' (aka 'matrix<float, 2, 2>'))}}
[shader("pixel")]
void bad_int_array(int c[2] : SV_CullDistance) {}
// dxil-error@-1 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 16 or 32 bit floating-point type (was 'int[2]')}}
// spirv-error@-2 {{semantic 'SV_CullDistance' must be a scalar or vector of up to 4 components of 32 bit floating-point type (was 'int[2]')}}

// An array uses one semantic index per element, so c uses indices 0 and 1 and
// overlaps d. This is rejected on both targets.
struct Overlap {
  float4 p : SV_Position;
  float c[2] : SV_CullDistance0; // #overlap_out_c
  float d : SV_CullDistance1; // #overlap_out_d
};
[shader("vertex")]
Overlap overlapping_output() { return (Overlap)0; }
// expected-error@#overlap_out_d {{semantic index overlap SV_CullDistance1}}
// expected-note@#overlap_out_c {{previous use is here}}
// expected-note@#overlap_out_d {{'d' used here}}
[shader("pixel")]
void overlapping_input(float c[2] : SV_CullDistance0, // #overlap_in_c
                       float d : SV_CullDistance1) {} // #overlap_in_d
// expected-error@#overlap_in_d {{semantic index overlap SV_CullDistance1}}
// expected-note@#overlap_in_c {{previous use is here}}
// expected-note@#overlap_in_d {{'d' declared here}}
