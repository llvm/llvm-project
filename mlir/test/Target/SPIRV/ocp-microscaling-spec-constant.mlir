// RUN: mlir-translate --no-implicit-module --test-spirv-roundtrip %s | FileCheck %s
// RUN: %if spirv-tools %{ mlir-translate --no-implicit-module --serialize-spirv %s | spirv-val --target-env spv1.6 %}

spirv.module Logical GLSL450 requires #spirv.vce<v1.0,
    [Shader, Linkage, Int8, Float4EXT, Float6EXT, Float8UnsignedE8M0EXT, MXInt8EXT],
    [SPV_EXT_float8, SPV_EXT_ocp_microscaling_types]> {
  // CHECK: spirv.SpecConstant @mx spec_id(7) = 64 : i8 : mxi8
  spirv.SpecConstant @mx spec_id(7) = 64 : i8 : mxi8

  // CHECK: spirv.SpecConstant @plain_i8 = 64 : i8
  spirv.SpecConstant @plain_i8 = 64 : i8

  // CHECK: spirv.SpecConstantComposite @mx_vector (@mx, @mx) : vector<2xmxi8>
  spirv.SpecConstantComposite @mx_vector (@mx, @mx) : vector<2xmxi8>

  // CHECK: spirv.SpecConstant @fp4 = {{.*}} : f4E2M1FN
  spirv.SpecConstant @fp4 = 1.0 : f4E2M1FN
  // CHECK: spirv.SpecConstant @fp6e2m3 = {{.*}} : f6E2M3FN
  spirv.SpecConstant @fp6e2m3 = 1.0 : f6E2M3FN
  // CHECK: spirv.SpecConstant @fp6e3m2 = {{.*}} : f6E3M2FN
  spirv.SpecConstant @fp6e3m2 = 1.0 : f6E3M2FN
  // CHECK: spirv.SpecConstant @fp8e8m0 = {{.*}} : f8E8M0FNU
  spirv.SpecConstant @fp8e8m0 = 1.0 : f8E8M0FNU

  // CHECK-LABEL: spirv.func @use_mx()
  spirv.func @use_mx() -> mxi8 "None" {
    // CHECK: spirv.mlir.referenceof @mx : mxi8
    %value = spirv.mlir.referenceof @mx : mxi8
    spirv.ReturnValue %value : mxi8
  }
}
