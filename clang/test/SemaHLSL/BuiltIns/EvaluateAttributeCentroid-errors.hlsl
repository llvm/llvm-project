// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library \
// RUN:   -finclude-default-header -fnative-half-type -verify %s
// RUN: %clang_cc1 -triple spirv-unknown-vulkan-library \
// RUN:   -finclude-default-header -fnative-half-type -verify %s

void arguments(float value) {
  __builtin_hlsl_evaluate_attribute_centroid();
  // expected-error@-1 {{too few arguments to function call, expected 1, have 0}}
  __builtin_hlsl_evaluate_attribute_centroid(value, value);
  // expected-error@-1 {{too many arguments to function call, expected 1, have 2}}
}

[shader("pixel")]
float position(float4 value : SV_Position) : SV_Target {
  return __builtin_hlsl_evaluate_attribute_centroid(value.x);
  // expected-error@-1 {{EvaluateAttributeCentroid requires a non-Position input semantic}}
}

[shader("pixel")]
float flat(nointerpolation float value : COLOR) : SV_Target {
  return __builtin_hlsl_evaluate_attribute_centroid(value);
  // expected-error@-1 {{EvaluateAttributeCentroid requires an input semantic with linear interpolation}}
}

void expressions(float value) {
  __builtin_hlsl_evaluate_attribute_centroid(1.0f);
  // expected-error@-1 {{EvaluateAttributeCentroid requires an input semantic}}
  __builtin_hlsl_evaluate_attribute_centroid(value + 1.0f);
  // expected-error@-1 {{EvaluateAttributeCentroid requires an input semantic}}
}

[shader("vertex")]
float4 vertex(float4 value : COLOR) : SV_Position {
  return __builtin_hlsl_evaluate_attribute_centroid(value);
  // expected-error@-1 {{EvaluateAttributeCentroid requires a pixel shader}}
}

void types(int integer, double wide, bool boolean, int2 vector_value) {
  __builtin_hlsl_evaluate_attribute_centroid(integer);
  // expected-error@-1 {{1st argument must be a scalar or vector of 16 or 32 bit floating-point types (was 'int')}}
  __builtin_hlsl_evaluate_attribute_centroid(wide);
  // expected-error@-1 {{1st argument must be a scalar or vector of 16 or 32 bit floating-point types (was 'double')}}
  __builtin_hlsl_evaluate_attribute_centroid(boolean);
  // expected-error@-1 {{1st argument must be a scalar or vector of 16 or 32 bit floating-point types (was 'bool')}}
  __builtin_hlsl_evaluate_attribute_centroid(vector_value);
  // expected-error@-1 {{1st argument must be a scalar or vector of 16 or 32 bit floating-point types (was 'int2'}}
}
