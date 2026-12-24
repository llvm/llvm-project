// RUN: mlir-opt --split-input-file --verify-diagnostics %s

func.func @invalid_mxi8_replicate_width() -> vector<2xmxi8> {
  // expected-error @+1 {{expected value attribute type 'mxi8', but got: 'i16'}}
  %result = spirv.EXT.ConstantCompositeReplicate [64 : i16] : vector<2xmxi8>
  return %result : vector<2xmxi8>
}

// -----

func.func @invalid_mxi8_replicate_array_size() -> !spirv.array<2 x !spirv.array<2 x mxi8>> {
  // expected-error @+1 {{expected value attribute type}}
  %result = spirv.EXT.ConstantCompositeReplicate [[64 : i8, -64 : i8, 32 : i8]] : !spirv.array<2 x !spirv.array<2 x mxi8>>
  return %result : !spirv.array<2 x !spirv.array<2 x mxi8>>
}

// -----

func.func @mismatched_mxi8_constituent(%vector: vector<2xmxi8>, %scalar: f32) -> vector<3xmxi8> {
  // expected-error @+1 {{operand element type mismatch: expected to be 'mxi8', but provided 'f32'}}
  %result = spirv.CompositeConstruct %vector, %scalar : (vector<2xmxi8>, f32) -> vector<3xmxi8>
  return %result : vector<3xmxi8>
}

// -----

func.func @mismatched_mxi8_array_elements() -> !spirv.array<2 x mxi8> {
  // expected-error @+1 {{result element type ('mxi8') does not match value element type ('i8')}}
  %result = spirv.Constant dense<[64, -64]> : tensor<2xi8> : !spirv.array<2 x mxi8>
  return %result : !spirv.array<2 x mxi8>
}

// -----

func.func @mismatched_mxi8_array_size() -> !spirv.array<3 x mxi8> {
  // expected-error @+1 {{result number of elements (3) does not match value number of elements (2)}}
  %result = spirv.Constant dense<tensor<2xmxi8> : [64 : i8, -64 : i8]> : !spirv.array<3 x mxi8>
  return %result : !spirv.array<3 x mxi8>
}

// -----

spirv.module Logical GLSL450 {
  // expected-error @+1 {{explicit value type requires an i8 default value and mxi8 type}}
  spirv.SpecConstant @invalid = 64 : i8 : f32
}

// -----

spirv.module Logical GLSL450 {
  // expected-error @+1 {{explicit value type requires an i8 default value and mxi8 type}}
  spirv.SpecConstant @invalid = 64 : i16 : mxi8
}

// -----

func.func @same_width(%base: i32, %offset: i32) -> f32 {
  // expected-error @+1 {{result components must be narrower than base components}}
  %0 = spirv.BitcastExtractEXT %base, %offset : i32, i32 to f32
  return %0 : f32
}

// -----

func.func @invalid_mxi8_constant() -> mxi8 {
  // expected-error @+1 {{does not match value type}}
  %0 = spirv.Constant 64 : i16 : mxi8
  return %0 : mxi8
}

// -----

func.func @signed_mxi8_constant() -> mxi8 {
  // expected-error @+1 {{does not match value type}}
  %0 = spirv.Constant 64 : si8 : mxi8
  return %0 : mxi8
}

// -----

spirv.module Logical GLSL450 {
  // expected-error @+1 {{explicit value type requires an i8 default value and mxi8 type}}
  spirv.SpecConstant @unsigned_mxi8 = 64 : ui8 : mxi8
}

// -----

func.func @different_components(%base: vector<2xi32>, %offset: i32) -> vector<3xf4E2M1FN> {
  // expected-error @+1 {{base and result must have the same number of components}}
  %0 = spirv.BitcastExtractEXT %base, %offset : vector<2xi32>, i32 to vector<3xf4E2M1FN>
  return %0 : vector<3xf4E2M1FN>
}

// -----

// expected-error @+1 {{FP4 and FP6 types require Function or Private storage}}
func.func @invalid_fp4_storage(%arg: !spirv.ptr<f4E2M1FN, StorageBuffer>)

// -----

// expected-error @+1 {{FP4 and FP6 types require Function or Private storage}}
func.func @invalid_fp6e2m3_storage(%arg: !spirv.ptr<f6E2M3FN, Workgroup>)

// -----

// expected-error @+1 {{FP4 and FP6 types require Function or Private storage}}
func.func @invalid_nested_fp6_storage(%arg: !spirv.ptr<!spirv.struct<(!spirv.array<2xf6E3M2FN>)>, Uniform>)

// -----

// expected-error @+1 {{microscaling types are not supported in matrices}}
func.func @invalid_matrix(%arg: !spirv.matrix<2xvector<2xf4E2M1FN>>)

// -----

// expected-error @+1 {{microscaling types are not supported in cooperative matrices}}
func.func @invalid_coop_matrix(%arg: !spirv.coopmatrix<2x2xf4E2M1FN, Subgroup, MatrixA>)

// -----

// expected-error @+1 {{microscaling types are not supported in images}}
func.func @invalid_image(%arg: !spirv.image<f8E8M0FNU, Dim2D, NoDepth, NonArrayed, SingleSampled, NeedSampler, Unknown>)

// -----

func.func @invalid_arithmetic(%arg: f6E2M3FN) -> f6E2M3FN {
  // expected-error @+1 {{but got 'f6E2M3FN'}}
  %0 = spirv.FAdd %arg, %arg : f6E2M3FN
  return %0 : f6E2M3FN
}

// -----

func.func @invalid_mxi8_arithmetic(%arg: mxi8) -> mxi8 {
  // expected-error @+1 {{but got 'mxi8'}}
  %0 = spirv.FAdd %arg, %arg : mxi8
  return %0 : mxi8
}

// -----

func.func @invalid_dot(%arg: vector<4xf4E2M1FN>) -> f4E2M1FN {
  // expected-error @+1 {{but got 'vector<4xf4E2M1FN>'}}
  %0 = spirv.Dot %arg, %arg : vector<4xf4E2M1FN> -> f4E2M1FN
  return %0 : f4E2M1FN
}

// -----

func.func @invalid_group(%arg: mxi8, %id: i32) -> mxi8 {
  // expected-error @+1 {{but got 'mxi8'}}
  %0 = spirv.GroupBroadcast <Workgroup> %arg, %id : mxi8, i32
  return %0 : mxi8
}

// -----

func.func @invalid_nonuniform(%arg: f8E8M0FNU) -> f8E8M0FNU {
  %id = spirv.Constant 0 : i32
  // expected-error @+1 {{but got 'f8E8M0FNU'}}
  %0 = spirv.GroupNonUniformBroadcast <Subgroup> %arg, %id : f8E8M0FNU, i32
  return %0 : f8E8M0FNU
}

// -----

// expected-error @+1 {{microscaling types are not supported in matrices}}
func.func @invalid_matrix_result() -> !spirv.matrix<2xvector<2xf6E3M2FN>>

// -----

func.func @scalar_vector_mismatch(%base: i32, %offset: i32) -> vector<2xf6E2M3FN> {
  // expected-error @+1 {{base and result must have the same number of components}}
  %0 = spirv.BitcastExtractEXT %base, %offset : i32, i32 to vector<2xf6E2M3FN>
  return %0 : vector<2xf6E2M3FN>
}

// -----

func.func @vector_scalar_mismatch(%base: vector<2xi32>, %offset: i32) -> f4E2M1FN {
  // expected-error @+1 {{base and result must have the same number of components}}
  %0 = spirv.BitcastExtractEXT %base, %offset : vector<2xi32>, i32 to f4E2M1FN
  return %0 : f4E2M1FN
}

// -----

func.func @vector_same_width(%base: vector<2xi32>, %offset: i32) -> vector<2xf32> {
  // expected-error @+1 {{result components must be narrower than base components}}
  %0 = spirv.BitcastExtractEXT %base, %offset : vector<2xi32>, i32 to vector<2xf32>
  return %0 : vector<2xf32>
}
