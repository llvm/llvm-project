// RUN: mlir-translate --no-implicit-module --test-spirv-roundtrip %s | mlir-opt | FileCheck %s
// RUN: %if spirv-tools %{ mlir-translate --no-implicit-module --serialize-spirv %s | spirv-val --target-env spv1.6 %}

spirv.module Logical GLSL450 requires #spirv.vce<v1.0,
    [Shader, Linkage, Int8, ReplicatedCompositesEXT, MXInt8EXT],
    [SPV_EXT_replicated_composites, SPV_EXT_float8, SPV_EXT_ocp_microscaling_types]> {
  // CHECK-LABEL: @vector
  // CHECK: spirv.EXT.ConstantCompositeReplicate [64 : i8] : vector<2xmxi8>
  spirv.func @vector() -> vector<2xmxi8> "None" {
    %result = spirv.EXT.ConstantCompositeReplicate [64 : i8] : vector<2xmxi8>
    spirv.ReturnValue %result : vector<2xmxi8>
  }

  // Reusing the same raw bits for i8 must produce a distinct constant.
  // CHECK-LABEL: @integer_vector
  // CHECK: spirv.EXT.ConstantCompositeReplicate [64 : i8] : vector<2xi8>
  spirv.func @integer_vector() -> vector<2xi8> "None" {
    %result = spirv.EXT.ConstantCompositeReplicate [64 : i8] : vector<2xi8>
    spirv.ReturnValue %result : vector<2xi8>
  }

  // CHECK-LABEL: @array
  // CHECK: spirv.EXT.ConstantCompositeReplicate [-64 : i8] : !spirv.array<3 x mxi8>
  spirv.func @array() -> !spirv.array<3 x mxi8> "None" {
    %result = spirv.EXT.ConstantCompositeReplicate [-64 : i8] : !spirv.array<3 x mxi8>
    spirv.ReturnValue %result : !spirv.array<3 x mxi8>
  }

  // CHECK-LABEL: @nested_scalar
  // CHECK: spirv.EXT.ConstantCompositeReplicate [32 : i8] : !spirv.array<2 x vector<2xmxi8>>
  spirv.func @nested_scalar() -> !spirv.array<2 x vector<2xmxi8>> "None" {
    %result = spirv.EXT.ConstantCompositeReplicate [32 : i8] : !spirv.array<2 x vector<2xmxi8>>
    spirv.ReturnValue %result : !spirv.array<2 x vector<2xmxi8>>
  }

  // CHECK-LABEL: @nested_array
  // CHECK: spirv.EXT.ConstantCompositeReplicate {{\[\[}}64 : i8, -64 : i8]] : !spirv.array<2 x !spirv.array<2 x mxi8>>
  spirv.func @nested_array() -> !spirv.array<2 x !spirv.array<2 x mxi8>> "None" {
    %result = spirv.EXT.ConstantCompositeReplicate [[64 : i8, -64 : i8]] : !spirv.array<2 x !spirv.array<2 x mxi8>>
    spirv.ReturnValue %result : !spirv.array<2 x !spirv.array<2 x mxi8>>
  }
}
