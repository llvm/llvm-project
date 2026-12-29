// RUN: not %clang_cc1 -triple dxil-pc-shadermodel6.3-library \
// RUN:   -finclude-default-header -emit-llvm -O0 -o - %s 2>&1 | FileCheck %s
// RUN: not %clang_cc1 -triple spirv-unknown-vulkan-library \
// RUN:   -finclude-default-header -emit-llvm -O0 -o - %s 2>&1 | FileCheck %s

float evaluate(float value) {
  return EvaluateAttributeCentroid(value);
}

// CHECK-DAG: EvaluateAttributeCentroid requires a non-Position input semantic
[shader("pixel")]
float position(float4 value : SV_Position) : SV_Target {
  return evaluate(value.x);
}

// CHECK-DAG: EvaluateAttributeCentroid requires an input semantic with linear interpolation
[shader("pixel")]
float flat(nointerpolation float value : COLOR) : SV_Target {
  return evaluate(value);
}

// CHECK-DAG: EvaluateAttributeCentroid requires an input semantic
[shader("pixel")]
float literal() : SV_Target {
  return evaluate(1.0f);
}

// CHECK-DAG: EvaluateAttributeCentroid requires an input semantic
[shader("pixel")]
float computed(float value : COLOR) : SV_Target {
  return evaluate(value + 1.0f);
}

// CHECK-DAG: EvaluateAttributeCentroid requires an input semantic
[shader("pixel")]
float modified_array(float2 values[2] : COLOR,
                     nointerpolation uint index : INDEX) : SV_Target {
  values[0].x += 1.0f;
  return evaluate(values[index].x);
}

__attribute__((noinline))
float evaluate_noinline(float value) {
  return EvaluateAttributeCentroid(value);
}

// CHECK-DAG: EvaluateAttributeCentroid requires an input semantic visible after inlining
[shader("pixel")]
float noinline_helper(float value : COLOR) : SV_Target {
  return evaluate_noinline(value);
}

// CHECK-DAG: EvaluateAttributeCentroid requires a pixel shader
[shader("vertex")]
float4 vertex(float4 value : COLOR) : SV_Position {
  return evaluate(value.x);
}
