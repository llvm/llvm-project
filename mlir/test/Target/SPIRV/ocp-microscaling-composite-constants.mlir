// RUN: mlir-translate --no-implicit-module --test-spirv-roundtrip %s | mlir-opt | FileCheck %s

// Composite attributes contain the raw i8 bits for both i8 and MXINT8 elements.
// Constants with the same attribute but different result types must stay distinct.
spirv.module Logical GLSL450 requires #spirv.vce<v1.0,
    [Shader, Int8, MXInt8EXT], [SPV_EXT_float8, SPV_EXT_ocp_microscaling_types]> {
  // CHECK-LABEL: spirv.func @arrays
  // CHECK: spirv.Constant [64 : i8, -64 : i8] : !spirv.array<2 x i8>
  // CHECK: spirv.Constant [64 : i8, -64 : i8] : !spirv.array<2 x mxi8>
  spirv.func @arrays() -> mxi8 "None" {
    %a = spirv.Constant [64 : i8, -64 : i8] : !spirv.array<2 x i8>
    %b = spirv.Constant [64 : i8, -64 : i8] : !spirv.array<2 x mxi8>
    %i = spirv.CompositeExtract %a[0 : i32] : !spirv.array<2 x i8>
    %mx = spirv.CompositeExtract %b[0 : i32] : !spirv.array<2 x mxi8>
    spirv.ReturnValue %mx : mxi8
  }

  // CHECK-LABEL: spirv.func @mixed_vector
  // CHECK: spirv.CompositeConstruct %{{.*}}, %{{.*}} : (vector<2xmxi8>, mxi8) -> vector<3xmxi8>
  spirv.func @mixed_vector(%vector: vector<2xmxi8>, %scalar: mxi8) -> vector<3xmxi8> "None" {
    %result = spirv.CompositeConstruct %vector, %scalar : (vector<2xmxi8>, mxi8) -> vector<3xmxi8>
    spirv.ReturnValue %result : vector<3xmxi8>
  }

  // Dense attributes must also support MXINT8 array elements.
  // CHECK-LABEL: spirv.func @dense_array
  // CHECK: spirv.Constant [64 : i8, -64 : i8] : !spirv.array<2 x mxi8>
  spirv.func @dense_array() -> !spirv.array<2 x mxi8> "None" {
    %result = spirv.Constant dense<tensor<2xmxi8> : [64 : i8, -64 : i8]> : !spirv.array<2 x mxi8>
    spirv.ReturnValue %result : !spirv.array<2 x mxi8>
  }

  // CHECK-LABEL: spirv.func @dense_nested_array
  // CHECK: spirv.Constant {{\[\[}}64 : i8, -64 : i8], [32 : i8, -32 : i8]] : !spirv.array<2 x !spirv.array<2 x mxi8>>
  spirv.func @dense_nested_array() -> !spirv.array<2 x !spirv.array<2 x mxi8>> "None" {
    %result = spirv.Constant dense<tensor<2x2xmxi8> : [[64 : i8, -64 : i8], [32 : i8, -32 : i8]]> : !spirv.array<2 x !spirv.array<2 x mxi8>>
    spirv.ReturnValue %result : !spirv.array<2 x !spirv.array<2 x mxi8>>
  }

  // Check the opposite serialization order with a different attribute value.
  // CHECK-LABEL: spirv.func @arrays_reversed
  // CHECK: spirv.Constant [32 : i8, -32 : i8] : !spirv.array<2 x mxi8>
  // CHECK: spirv.Constant [32 : i8, -32 : i8] : !spirv.array<2 x i8>
  spirv.func @arrays_reversed() -> i8 "None" {
    %a = spirv.Constant [32 : i8, -32 : i8] : !spirv.array<2 x mxi8>
    %b = spirv.Constant [32 : i8, -32 : i8] : !spirv.array<2 x i8>
    %mx = spirv.CompositeExtract %a[0 : i32] : !spirv.array<2 x mxi8>
    %i = spirv.CompositeExtract %b[0 : i32] : !spirv.array<2 x i8>
    spirv.ReturnValue %i : i8
  }

  // These structs also reuse the attribute used by @arrays above.
  // CHECK-LABEL: spirv.func @structs
  // CHECK: spirv.Constant [64 : i8, -64 : i8] : !spirv.struct<(i8, i8)>
  // CHECK: spirv.Constant [64 : i8, -64 : i8] : !spirv.struct<(mxi8, mxi8)>
  spirv.func @structs() -> mxi8 "None" {
    %a = spirv.Constant [64 : i8, -64 : i8] : !spirv.struct<(i8, i8)>
    %b = spirv.Constant [64 : i8, -64 : i8] : !spirv.struct<(mxi8, mxi8)>
    %i = spirv.CompositeExtract %a[0 : i32] : !spirv.struct<(i8, i8)>
    %mx = spirv.CompositeExtract %b[0 : i32] : !spirv.struct<(mxi8, mxi8)>
    spirv.ReturnValue %mx : mxi8
  }
}
