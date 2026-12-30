// RUN: mlir-translate --no-implicit-module --test-spirv-roundtrip --split-input-file %s | FileCheck %s
// RUN: mlir-translate --no-implicit-module --test-spirv-roundtrip --split-input-file --mlir-print-op-generic %s | FileCheck %s --check-prefix=GENERIC

// RUN: %if spirv-tools %{ rm -rf %t %}
// RUN: %if spirv-tools %{ mkdir %t %}
// RUN: %if spirv-tools %{ mlir-translate --no-implicit-module --serialize-spirv --split-input-file --spirv-save-validation-files-with-prefix=%t/module %s %}
// RUN: %if spirv-tools %{ spirv-val %t %}

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {
  // CHECK: spirv.SpecConstant @sc_true = true
  spirv.SpecConstant @sc_true = true
  // CHECK: spirv.SpecConstant @sc_false spec_id(1) = false
  spirv.SpecConstant @sc_false spec_id(1) = false

  // CHECK: spirv.SpecConstant @sc_int = -5 : i32
  spirv.SpecConstant @sc_int = -5 : i32

  // CHECK: spirv.SpecConstant @sc_float spec_id(5) = 1.000000e+00 : f32
  spirv.SpecConstant @sc_float spec_id(5) = 1. : f32

  // CHECK: spirv.SpecConstantComposite @scc (@sc_int, @sc_int) : !spirv.array<2 x i32>
  spirv.SpecConstantComposite @scc (@sc_int, @sc_int) : !spirv.array<2 x i32>

  // CHECK-LABEL: @use
  spirv.func @use() -> (i32) "None" {
    // We materialize a `spirv.mlir.referenceof` op at every use of a
    // specialization constant in the deserializer. So two ops here.
    // CHECK: %[[USE1:.*]] = spirv.mlir.referenceof @sc_int : i32
    // CHECK: %[[USE2:.*]] = spirv.mlir.referenceof @sc_int : i32
    // CHECK: spirv.IAdd %[[USE1]], %[[USE2]]

    %0 = spirv.mlir.referenceof @sc_int : i32
    %1 = spirv.IAdd %0, %0 : i32
    spirv.ReturnValue %1 : i32
  }

  // CHECK-LABEL: @use
  spirv.func @use_composite() -> (i32) "None" {
    // We materialize a `spirv.mlir.referenceof` op at every use of a
    // specialization constant in the deserializer. So two ops here.
    // CHECK: %[[USE1:.*]] = spirv.mlir.referenceof @scc : !spirv.array<2 x i32>
    // CHECK: %[[ITM0:.*]] = spirv.CompositeExtract %[[USE1]][0 : i32] : !spirv.array<2 x i32>
    // CHECK: %[[USE2:.*]] = spirv.mlir.referenceof @scc : !spirv.array<2 x i32>
    // CHECK: %[[ITM1:.*]] = spirv.CompositeExtract %[[USE2]][1 : i32] : !spirv.array<2 x i32>
    // CHECK: spirv.IAdd %[[ITM0]], %[[ITM1]]

    %0 = spirv.mlir.referenceof @scc : !spirv.array<2 x i32>
    %1 = spirv.CompositeExtract %0[0 : i32] : !spirv.array<2 x i32>
    %2 = spirv.CompositeExtract %0[1 : i32] : !spirv.array<2 x i32>
    %3 = spirv.IAdd %1, %2 : i32
    spirv.ReturnValue %3 : i32
  }
}

// -----

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {

  spirv.SpecConstant @sc_f32_1 = 1.5 : f32
  spirv.SpecConstant @sc_f32_2 = 2.5 : f32
  spirv.SpecConstant @sc_f32_3 = 3.5 : f32

  spirv.SpecConstant @sc_i32_1 = 1   : i32

  // CHECK: spirv.SpecConstantComposite @scc_array (@sc_f32_1, @sc_f32_2, @sc_f32_3) : !spirv.array<3 x f32>
  spirv.SpecConstantComposite @scc_array (@sc_f32_1, @sc_f32_2, @sc_f32_3) : !spirv.array<3 x f32>

  // CHECK: spirv.SpecConstantComposite @scc_struct (@sc_i32_1, @sc_f32_2, @sc_f32_3) : !spirv.struct<(i32, f32, f32)>
  spirv.SpecConstantComposite @scc_struct (@sc_i32_1, @sc_f32_2, @sc_f32_3) : !spirv.struct<(i32, f32, f32)>

  // CHECK: spirv.SpecConstantComposite @scc_vector (@sc_f32_1, @sc_f32_2, @sc_f32_3) : vector<3xf32>
  spirv.SpecConstantComposite @scc_vector (@sc_f32_1, @sc_f32_2, @sc_f32_3) : vector<3 x f32>

  // CHECK: spirv.SpecConstantComposite @scc_nested (@scc_vector, @scc_vector) : !spirv.array<2 x vector<3xf32>>
  spirv.SpecConstantComposite @scc_nested (@scc_vector, @scc_vector) : !spirv.array<2 x vector<3 x f32>>

  // CHECK: spirv.SpecConstantComposite @scc_mixed (@sc_i32_1, @scc_vector) : !spirv.struct<(i32, vector<3xf32>)>
  spirv.SpecConstantComposite @scc_mixed (@sc_i32_1, @scc_vector) : !spirv.struct<(i32, vector<3 x f32>)>
}

// -----

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {

  spirv.SpecConstant @sc_f32_1 = 1.5 : f32
  spirv.SpecConstant @sc_f32_2 = 2.5 : f32
  spirv.SpecConstant @sc_f32_3 = 3.5 : f32

  spirv.SpecConstant @sc_i32_1 = 1   : i32

  // CHECK: spirv.SpecConstantComposite @scc_array (@sc_f32_1, @sc_f32_2, @sc_f32_3) : !spirv.array<3 x f32>
  spirv.SpecConstantComposite @scc_array (@sc_f32_1, @sc_f32_2, @sc_f32_3) : !spirv.array<3 x f32>

  // CHECK: spirv.SpecConstantComposite @scc_struct (@sc_i32_1, @sc_f32_2, @sc_f32_3) : !spirv.struct<(i32, f32, f32)>
  spirv.SpecConstantComposite @scc_struct (@sc_i32_1, @sc_f32_2, @sc_f32_3) : !spirv.struct<(i32, f32, f32)>

  // CHECK: spirv.SpecConstantComposite @scc_vector (@sc_f32_1, @sc_f32_2, @sc_f32_3) : vector<3xf32>
  spirv.SpecConstantComposite @scc_vector (@sc_f32_1, @sc_f32_2, @sc_f32_3) : vector<3 x f32>
}

// -----

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage, ReplicatedCompositesEXT], [SPV_EXT_replicated_composites]> {

  spirv.SpecConstant @sc_i32_1 = 1 : i32

  // CHECK: spirv.EXT.SpecConstantCompositeReplicate @scc_splat_array_of_i32 (@sc_i32_1) : !spirv.array<3 x i32>
  spirv.EXT.SpecConstantCompositeReplicate @scc_splat_array_of_i32 (@sc_i32_1) : !spirv.array<3 x i32>

  // CHECK: spirv.EXT.SpecConstantCompositeReplicate @scc_splat_struct_of_i32 (@sc_i32_1) : !spirv.struct<(i32, i32, i32)>
  spirv.EXT.SpecConstantCompositeReplicate @scc_splat_struct_of_i32 (@sc_i32_1) : !spirv.struct<(i32, i32, i32)>

  // CHECK: spirv.EXT.SpecConstantCompositeReplicate @scc_splat_vector_of_i32 (@sc_i32_1) : vector<3xi32>
  spirv.EXT.SpecConstantCompositeReplicate @scc_splat_vector_of_i32 (@sc_i32_1) : vector<3 x i32>

  spirv.SpecConstant @sc_f32_1 = 1.0 : f32

  // CHECK: spirv.EXT.SpecConstantCompositeReplicate @scc_splat_array_of_f32 (@sc_f32_1) : !spirv.array<3 x f32>
  spirv.EXT.SpecConstantCompositeReplicate @scc_splat_array_of_f32 (@sc_f32_1) : !spirv.array<3 x f32>

  // CHECK: spirv.EXT.SpecConstantCompositeReplicate @scc_splat_struct_of_f32 (@sc_f32_1) : !spirv.struct<(f32, f32, f32)>
  spirv.EXT.SpecConstantCompositeReplicate @scc_splat_struct_of_f32 (@sc_f32_1) : !spirv.struct<(f32, f32, f32)>

  // CHECK: spirv.EXT.SpecConstantCompositeReplicate @scc_splat_vector_of_f32 (@sc_f32_1) : vector<3xf32>
  spirv.EXT.SpecConstantCompositeReplicate @scc_splat_vector_of_f32 (@sc_f32_1) : vector<3 x f32>
}

// -----

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {

  spirv.SpecConstant @sc_i32_1 = 1 : i32

  spirv.func @use_composite() -> (i32) "None" {
    // CHECK: [[USE1:%.*]] = spirv.mlir.referenceof @sc_i32_1 : i32
    // CHECK: [[USE2:%.*]] = spirv.Constant 0 : i32

    // CHECK: [[RES1:%.*]] = spirv.SpecConstantOperation wraps "spirv.ISub"([[USE1]], [[USE2]]) : (i32, i32) -> i32

    // CHECK: [[USE3:%.*]] = spirv.mlir.referenceof @sc_i32_1 : i32

    // CHECK: [[RES2:%.*]] = spirv.SpecConstantOperation wraps "spirv.ISub"([[USE3]], [[USE2]]) : (i32, i32) -> i32

    %0 = spirv.mlir.referenceof @sc_i32_1 : i32
    %1 = spirv.Constant 0 : i32
    %2 = spirv.SpecConstantOperation wraps "spirv.ISub"(%0, %1) : (i32, i32) -> i32

    // CHECK: [[RES3:%.*]] = spirv.SpecConstantOperation wraps "spirv.IMul"([[RES1]], [[RES2]]) : (i32, i32) -> i32
    %3 = spirv.SpecConstantOperation wraps "spirv.IMul"(%2, %2) : (i32, i32) -> i32

    // Make sure deserialization continues from the right place after creating
    // the previous op.
    // CHECK: spirv.ReturnValue [[RES3]]
    spirv.ReturnValue %3 : i32
  }

  // CHECK-LABEL: @use_in_phi
  spirv.func @use_in_phi() -> (i32) "None" {
    // CHECK:      [[USE1:%.*]] = spirv.mlir.referenceof @sc_i32_1 : i32
    // CHECK-NEXT: [[USE2:%.*]] = spirv.mlir.referenceof @sc_i32_1 : i32
    // CHECK-NEXT: [[RES:%.*]] = spirv.SpecConstantOperation wraps "spirv.IAdd"([[USE1]], [[USE2]]) : (i32, i32) -> i32
    // CHECK-NEXT: spirv.Branch ^[[BB:bb[0-9]+]]([[RES]] : i32)
    // CHECK-NEXT: ^[[BB]]([[ARG:%.*]]: i32):
    // CHECK-NEXT: spirv.ReturnValue [[ARG]]
    %0 = spirv.mlir.referenceof @sc_i32_1 : i32
    %1 = spirv.SpecConstantOperation wraps "spirv.IAdd"(%0, %0) : (i32, i32) -> i32
    spirv.Branch ^bb1(%1 : i32)
  ^bb1(%2: i32):
    spirv.ReturnValue %2 : i32
  }

  // CHECK-LABEL: @composite_extract
  spirv.func @composite_extract() -> (i32) "None" {
    // CHECK: spirv.SpecConstantOperation wraps "spirv.CompositeExtract"({{%.*}}) <{indices = [1 : i32]}> : (vector<2xi32>) -> i32
    %0 = spirv.Constant dense<[1, 2]> : vector<2xi32>
    %1 = spirv.SpecConstantOperation wraps "spirv.CompositeExtract"(%0) <{indices = [1 : i32]}> : (vector<2xi32>) -> i32
    spirv.ReturnValue %1 : i32
  }

  // CHECK-LABEL: @composite_insert
  spirv.func @composite_insert() -> (!spirv.array<2 x vector<2xi32>>) "None" {
    // CHECK: spirv.SpecConstantOperation wraps "spirv.CompositeInsert"({{%.*}}, {{%.*}}) <{indices = [1 : i32, 0 : i32]}> : (i32, !spirv.array<2 x vector<2xi32>>) -> !spirv.array<2 x vector<2xi32>>
    %0 = spirv.mlir.referenceof @sc_i32_1 : i32
    %1 = spirv.Constant [dense<[1, 2]> : vector<2xi32>, dense<[3, 4]> : vector<2xi32>] : !spirv.array<2 x vector<2xi32>>
    %2 = spirv.SpecConstantOperation wraps "spirv.CompositeInsert"(%0, %1) <{indices = [1 : i32, 0 : i32]}> : (i32, !spirv.array<2 x vector<2xi32>>) -> !spirv.array<2 x vector<2xi32>>
    spirv.ReturnValue %2 : !spirv.array<2 x vector<2xi32>>
  }

  // Check with spirv-val that the decoration is not put on OpSpecConstantOp.
  // CHECK-LABEL: @wrapped_op_decoration
  spirv.func @wrapped_op_decoration() -> (i32) "None" {
    // CHECK: spirv.SpecConstantOperation wraps "spirv.IAdd"({{%.*}}, {{%.*}}) : (i32, i32) -> i32
    %0 = spirv.mlir.referenceof @sc_i32_1 : i32
    %1 = spirv.SpecConstantOperation wraps "spirv.IAdd"(%0, %0) {no_signed_wrap} : (i32, i32) -> i32
    spirv.ReturnValue %1 : i32
  }
}

// -----

spirv.module Logical GLSL450 requires #spirv.vce<v1.0, [Shader, Linkage], []> {
  // GENERIC: "spirv.SpecConstant"() <{default_value = 1.000000e+00 : f32, sym_name = "sc_relaxed"}> {relaxed_precision, spec_id = 3 : i32} : () -> ()
  "spirv.SpecConstant"() <{default_value = 1.0 : f32, sym_name = "sc_relaxed"}> {relaxed_precision, spec_id = 3 : i32} : () -> ()
}
