// RUN: mlir-translate --no-implicit-module --test-spirv-roundtrip %s | FileCheck %s
// RUNx: %if spirv-tools %{ mlir-translate --no-implicit-module --serialize-spirv %s | spirv-val %}

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {
  // CHECK-LABEL: sym_name = "same_value_different_composite_types"
  spirv.func @same_value_different_composite_types() -> (!spirv.array<2 x i32>) "None" {
    // CHECK: "spirv.Constant"() <{value = [1 : i32, 2 : i32]}> : () -> !spirv.array<2 x i32>
    %0 = spirv.Constant [1 : i32, 2 : i32] : !spirv.array<2 x i32>
    spirv.ReturnValue %0 : !spirv.array<2 x i32>
  }

  // CHECK-LABEL: sym_name = "same_value_different_composite_types_struct"
  spirv.func @same_value_different_composite_types_struct() -> (!spirv.struct<(i32, i32)>) "None" {
    // CHECK: "spirv.Constant"() <{value = [1 : i32, 2 : i32]}> : () -> !spirv.array<2 x i32>
    %0 = spirv.Constant [1 : i32, 2 : i32] : !spirv.struct<(i32, i32)>
    spirv.ReturnValue %0 : !spirv.struct<(i32, i32)>
  }

  // CHECK-LABEL: sym_name = "same_value_different_composite_types_stride"
  spirv.func @same_value_different_composite_types_stride() -> (!spirv.array<2 x i32, stride=4>) "None" {
    // CHECK: "spirv.Constant"() <{value = [1 : i32, 2 : i32]}> : () -> !spirv.array<2 x i32>
    %0 = spirv.Constant [1 : i32, 2 : i32] : !spirv.array<2 x i32, stride=4>
    spirv.ReturnValue %0 : !spirv.array<2 x i32, stride=4>
  }
}
