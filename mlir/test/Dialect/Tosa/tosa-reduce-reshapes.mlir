// RUN: mlir-opt --split-input-file --verify-each --tosa-reduce-reshapes %s | FileCheck %s
// RUN: mlir-opt --split-input-file --verify-each --tosa-reduce-reshapes --tosa-reduce-transposes %s | FileCheck %s --check-prefix=PIPELINE
// RUN: mlir-opt --split-input-file --verify-each --tosa-reduce-transposes --tosa-reduce-reshapes --tosa-reduce-transposes %s | FileCheck %s --check-prefix=PIPELINE

// CHECK-LABEL: @propagate_through_chain
// CHECK-DAG: %[[BIAS:.*]] = tosa.const values(dense<1.000000e+00> : tensor<1x1x1xf32>) : () -> tensor<1x1x1xf32>
// CHECK-DAG: %[[INPUT:.*]] = tosa.reshape %arg0{{.*}} -> tensor<2x3x4xf32>
// CHECK: %[[ADD:.*]] = tosa.add %[[INPUT]], %[[BIAS]] : (tensor<2x3x4xf32>, tensor<1x1x1xf32>) -> tensor<2x3x4xf32>
// CHECK: %[[ABS:.*]] = tosa.abs %[[ADD]] : (tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK: %[[CAST:.*]] = tosa.cast %[[ABS]]{{.*}} : (tensor<2x3x4xf32>) -> tensor<2x3x4xf16>
// CHECK: return %[[CAST]]
func.func @propagate_through_chain(%arg0: tensor<24xf32>) -> tensor<2x3x4xf16> {
  %bias = "tosa.const"() <{values = dense<1.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %add = tosa.add %arg0, %bias : (tensor<24xf32>, tensor<1xf32>) -> tensor<24xf32>
  %abs = tosa.abs %add : (tensor<24xf32>) -> tensor<24xf32>
  %cast = tosa.cast %abs : (tensor<24xf32>) -> tensor<24xf16>
  %shape = tosa.const_shape values(dense<[2, 3, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %cast, %shape : (tensor<24xf16>, !tosa.shape<3>) -> tensor<2x3x4xf16>
  return %reshape : tensor<2x3x4xf16>
}

// -----

// CHECK-LABEL: @propagate_through_cast
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<2x3x4xf16>
// CHECK: %[[CAST:.*]] = tosa.cast %[[RESHAPE]]{{.*}} : (tensor<2x3x4xf16>) -> tensor<2x3x4xf32>
// CHECK: return %[[CAST]]
func.func @propagate_through_cast(%arg0: tensor<24xf16>) -> tensor<2x3x4xf32> {
  %cast = tosa.cast %arg0 : (tensor<24xf16>) -> tensor<24xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %cast, %shape : (tensor<24xf32>, !tosa.shape<3>) -> tensor<2x3x4xf32>
  return %reshape : tensor<2x3x4xf32>
}

// -----

// CHECK-LABEL: @propagate_scalar_through_cast
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x1xf16>
// CHECK: %[[CAST:.*]] = tosa.cast %[[RESHAPE]]{{.*}} : (tensor<1x1xf16>) -> tensor<1x1xf32>
// CHECK: return %[[CAST]]
func.func @propagate_scalar_through_cast(%arg0: tensor<f16>) -> tensor<1x1xf32> {
  %cast = tosa.cast %arg0 : (tensor<f16>) -> tensor<f32>
  %shape = tosa.const_shape values(dense<[1, 1]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %reshape = tosa.reshape %cast, %shape : (tensor<f32>, !tosa.shape<2>) -> tensor<1x1xf32>
  return %reshape : tensor<1x1xf32>
}

// -----

// CHECK-LABEL: @keep_scalar_collapse
// CHECK: %[[CAST:.*]] = tosa.cast %arg0{{.*}} : (tensor<1x1xf16>) -> tensor<1x1xf32>
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[CAST]]{{.*}} -> tensor<f32>
// CHECK: return %[[RESHAPE]]
func.func @keep_scalar_collapse(%arg0: tensor<1x1xf16>) -> tensor<f32> {
  %cast = tosa.cast %arg0 : (tensor<1x1xf16>) -> tensor<1x1xf32>
  %shape = tosa.const_shape values(dense<> : tensor<0xindex>) : () -> !tosa.shape<0>
  %reshape = tosa.reshape %cast, %shape : (tensor<1x1xf32>, !tosa.shape<0>) -> tensor<f32>
  return %reshape : tensor<f32>
}

// -----

// CHECK-LABEL: @propagate_through_integer_cast
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<2x3x4xi8>
// CHECK: %[[CAST:.*]] = tosa.cast %[[RESHAPE]]{{.*}} : (tensor<2x3x4xi8>) -> tensor<2x3x4xi32>
// CHECK: return %[[CAST]]
func.func @propagate_through_integer_cast(%arg0: tensor<24xi8>) -> tensor<2x3x4xi32> {
  %cast = tosa.cast %arg0 : (tensor<24xi8>) -> tensor<24xi32>
  %shape = tosa.const_shape values(dense<[2, 3, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %cast, %shape : (tensor<24xi32>, !tosa.shape<3>) -> tensor<2x3x4xi32>
  return %reshape : tensor<2x3x4xi32>
}

// -----

// CHECK-LABEL: @keep_cast_from_block_scaled
// CHECK: %[[CAST:.*]] = tosa.cast %arg0
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[CAST]]{{.*}} -> tensor<32x2x16xf32>
// CHECK: return %[[RESHAPE]]
func.func @keep_cast_from_block_scaled(%arg0: tensor<32x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>) -> tensor<32x2x16xf32> {
  %cast = tosa.cast %arg0 : (tensor<32x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>) -> tensor<32x32xf32>
  %shape = tosa.const_shape values(dense<[32, 2, 16]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %cast, %shape : (tensor<32x32xf32>, !tosa.shape<3>) -> tensor<32x2x16xf32>
  return %reshape : tensor<32x2x16xf32>
}

// -----

// CHECK-LABEL: @keep_cast_to_block_scaled
// CHECK: %[[CAST:.*]] = tosa.cast %arg0
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[CAST]]{{.*}} -> tensor<32x1x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>
// CHECK: return %[[RESHAPE]]
func.func @keep_cast_to_block_scaled(%arg0: tensor<32x32xf32>) -> tensor<32x1x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>> {
  %cast = tosa.cast %arg0 : (tensor<32x32xf32>) -> tensor<32x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>
  %shape = tosa.const_shape values(dense<[32, 1, 32]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %cast, %shape : (tensor<32x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>, !tosa.shape<3>) -> tensor<32x1x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>
  return %reshape : tensor<32x1x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>
}

// -----

// CHECK-LABEL: @keep_two_non_foldable_operands
// CHECK: %[[ADD:.*]] = tosa.add %arg0, %arg1 : (tensor<24xf32>, tensor<24xf32>) -> tensor<24xf32>
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[ADD]]{{.*}} -> tensor<2x3x4xf32>
// CHECK: return %[[RESHAPE]]
func.func @keep_two_non_foldable_operands(%arg0: tensor<24xf32>, %arg1: tensor<24xf32>) -> tensor<2x3x4xf32> {
  %add = tosa.add %arg0, %arg1 : (tensor<24xf32>, tensor<24xf32>) -> tensor<24xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %add, %shape : (tensor<24xf32>, !tosa.shape<3>) -> tensor<2x3x4xf32>
  return %reshape : tensor<2x3x4xf32>
}

// -----

// CHECK-LABEL: @keep_shared_reshape
// CHECK: %[[SHARED:.*]] = tosa.reshape %arg0{{.*}} -> tensor<2x3xf32>
// CHECK: %[[SUM:.*]] = tosa.add %[[SHARED]], %arg1 : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: %[[RESULT:.*]] = tosa.reshape %[[SUM]]{{.*}} -> tensor<1x2x3xf32>
// CHECK: return %[[RESULT]], %[[SHARED]]
func.func @keep_shared_reshape(%arg0: tensor<6xf32>, %arg1: tensor<2x3xf32>) -> (tensor<1x2x3xf32>, tensor<2x3xf32>) {
  %input_shape = tosa.const_shape values(dense<[2, 3]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %shared = tosa.reshape %arg0, %input_shape : (tensor<6xf32>, !tosa.shape<2>) -> tensor<2x3xf32>
  %sum = tosa.add %shared, %arg1 : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %output_shape = tosa.const_shape values(dense<[1, 2, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %result = tosa.reshape %sum, %output_shape : (tensor<2x3xf32>, !tosa.shape<3>) -> tensor<1x2x3xf32>
  return %result, %shared : tensor<1x2x3xf32>, tensor<2x3xf32>
}

// -----

// CHECK-LABEL: @propagate_foldable_operands
// CHECK: %[[LHS:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x2x3x4xf32>
// CHECK: %[[RHS:.*]] = tosa.reshape %arg1{{.*}} -> tensor<1x1x1x4xf16>
// CHECK: %[[CAST:.*]] = tosa.cast %[[RHS]]{{.*}} : (tensor<1x1x1x4xf16>) -> tensor<1x1x1x4xf32>
// CHECK: %[[ADD:.*]] = tosa.add %[[LHS]], %[[CAST]] : (tensor<1x2x3x4xf32>, tensor<1x1x1x4xf32>) -> tensor<1x2x3x4xf32>
// CHECK: return %[[ADD]]
func.func @propagate_foldable_operands(%arg0: tensor<1x6x4xf32>, %arg1: tensor<4xf16>) -> tensor<1x2x3x4xf32> {
  %flat_shape = tosa.const_shape values(dense<[6, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %flat = tosa.reshape %arg0, %flat_shape : (tensor<1x6x4xf32>, !tosa.shape<2>) -> tensor<6x4xf32>
  %bias_shape = tosa.const_shape values(dense<[1, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %bias_2d = tosa.reshape %arg1, %bias_shape : (tensor<4xf16>, !tosa.shape<2>) -> tensor<1x4xf16>
  %bias = tosa.cast %bias_2d : (tensor<1x4xf16>) -> tensor<1x4xf32>
  %add = tosa.add %flat, %bias : (tensor<6x4xf32>, tensor<1x4xf32>) -> tensor<6x4xf32>
  %target_shape = tosa.const_shape values(dense<[1, 2, 3, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %reshape = tosa.reshape %add, %target_shape : (tensor<6x4xf32>, !tosa.shape<4>) -> tensor<1x2x3x4xf32>
  return %reshape : tensor<1x2x3x4xf32>
}

// -----

// CHECK-LABEL: @keep_shared_producer
// CHECK: %[[CAST:.*]] = tosa.cast %arg0{{.*}} : (tensor<24xf16>) -> tensor<24xf32>
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[CAST]]{{.*}} -> tensor<2x3x4xf32>
// CHECK: return %[[RESHAPE]], %[[CAST]]
func.func @keep_shared_producer(%arg0: tensor<24xf16>) -> (tensor<2x3x4xf32>, tensor<24xf32>) {
  %cast = tosa.cast %arg0 : (tensor<24xf16>) -> tensor<24xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %cast, %shape : (tensor<24xf32>, !tosa.shape<3>) -> tensor<2x3x4xf32>
  return %reshape, %cast : tensor<2x3x4xf32>, tensor<24xf32>
}

// -----

// CHECK-LABEL: @propagate_non_leading_broadcast
// CHECK-DAG: %[[BIAS:.*]] = tosa.const values(dense<1.000000e+00> : tensor<4x1x1xf32>) : () -> tensor<4x1x1xf32>
// CHECK-DAG: %[[INPUT:.*]] = tosa.reshape %arg0{{.*}} -> tensor<4x2x3xf32>
// CHECK: %[[ADD:.*]] = tosa.add %[[INPUT]], %[[BIAS]] : (tensor<4x2x3xf32>, tensor<4x1x1xf32>) -> tensor<4x2x3xf32>
// CHECK: return %[[ADD]]
func.func @propagate_non_leading_broadcast(%arg0: tensor<4x6xf32>) -> tensor<4x2x3xf32> {
  %bias = "tosa.const"() <{values = dense<1.0> : tensor<4x1xf32>}> : () -> tensor<4x1xf32>
  %add = tosa.add %arg0, %bias : (tensor<4x6xf32>, tensor<4x1xf32>) -> tensor<4x6xf32>
  %shape = tosa.const_shape values(dense<[4, 2, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %add, %shape : (tensor<4x6xf32>, !tosa.shape<3>) -> tensor<4x2x3xf32>
  return %reshape : tensor<4x2x3xf32>
}

// -----

// CHECK-LABEL: @propagate_preserves_properties
// CHECK-DAG: %[[BIAS:.*]] = tosa.const values(dense<1.000000e+00> : tensor<1x1xf32>) : () -> tensor<1x1xf32>
// CHECK-DAG: %[[INPUT:.*]] = tosa.reshape %arg0{{.*}} -> tensor<2x3xf32>
// CHECK: %[[MAX:.*]] = tosa.maximum %[[INPUT]], %[[BIAS]] nan_mode<IGNORE> : (tensor<2x3xf32>, tensor<1x1xf32>) -> tensor<2x3xf32>
// CHECK: return %[[MAX]]
func.func @propagate_preserves_properties(%arg0: tensor<6xf32>) -> tensor<2x3xf32> {
  %bias = "tosa.const"() <{values = dense<1.0> : tensor<1xf32>}> : () -> tensor<1xf32>
  %maximum = tosa.maximum %arg0, %bias nan_mode<IGNORE> : (tensor<6xf32>, tensor<1xf32>) -> tensor<6xf32>
  %shape = tosa.const_shape values(dense<[2, 3]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %reshape = tosa.reshape %maximum, %shape : (tensor<6xf32>, !tosa.shape<2>) -> tensor<2x3xf32>
  return %reshape : tensor<2x3xf32>
}

// -----

// CHECK-LABEL: @fold_single_use_non_splat_constant
// CHECK-DAG: %[[CONST:.*]] = tosa.const values(dense<{{.*}}> : tensor<2x3xf32>) : () -> tensor<2x3xf32>
// CHECK-DAG: %[[INPUT:.*]] = tosa.reshape %arg0{{.*}} -> tensor<2x3xf32>
// CHECK: %[[ADD:.*]] = tosa.add %[[INPUT]], %[[CONST]] : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
// CHECK: return %[[ADD]]
func.func @fold_single_use_non_splat_constant(%arg0: tensor<6xf32>) -> tensor<2x3xf32> {
  %constant = "tosa.const"() <{values = dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]> : tensor<6xf32>}> : () -> tensor<6xf32>
  %add = tosa.add %arg0, %constant : (tensor<6xf32>, tensor<6xf32>) -> tensor<6xf32>
  %shape = tosa.const_shape values(dense<[2, 3]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %reshape = tosa.reshape %add, %shape : (tensor<6xf32>, !tosa.shape<2>) -> tensor<2x3xf32>
  return %reshape : tensor<2x3xf32>
}

// -----

// CHECK-LABEL: @keep_shared_non_splat_constant
// CHECK: %[[CONST:.*]] = tosa.const values(dense<[1.000000e+00, 2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00, 6.000000e+00]> : tensor<6xf32>) : () -> tensor<6xf32>
// CHECK: %[[ADD:.*]] = tosa.add %arg0, %[[CONST]] : (tensor<6xf32>, tensor<6xf32>) -> tensor<6xf32>
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[ADD]]{{.*}} -> tensor<2x3xf32>
// CHECK: return %[[RESHAPE]], %[[CONST]]
func.func @keep_shared_non_splat_constant(%arg0: tensor<6xf32>) -> (tensor<2x3xf32>, tensor<6xf32>) {
  %constant = "tosa.const"() <{values = dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]> : tensor<6xf32>}> : () -> tensor<6xf32>
  %add = tosa.add %arg0, %constant : (tensor<6xf32>, tensor<6xf32>) -> tensor<6xf32>
  %shape = tosa.const_shape values(dense<[2, 3]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %reshape = tosa.reshape %add, %shape : (tensor<6xf32>, !tosa.shape<2>) -> tensor<2x3xf32>
  return %reshape, %constant : tensor<2x3xf32>, tensor<6xf32>
}

// -----

// A leading unit dimension moves before each matmul input transpose.
// CHECK-LABEL: @propagate_through_matmul_input_transposes
// CHECK-DAG: %[[LHS:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x4x2xf32>
// CHECK-DAG: %[[LT:.*]] = tosa.transpose %[[LHS]] perms([0, 2, 1]) : (tensor<1x4x2xf32>) -> tensor<1x2x4xf32>
// CHECK-DAG: %[[RHS:.*]] = tosa.reshape %arg1{{.*}} -> tensor<1x3x4xf32>
// CHECK-DAG: %[[RT:.*]] = tosa.transpose %[[RHS]] perms([0, 2, 1]) : (tensor<1x3x4xf32>) -> tensor<1x4x3xf32>
// CHECK: %[[RESULT:.*]] = tosa.matmul %[[LT]], %[[RT]],
// CHECK: return %[[RESULT]]
func.func @propagate_through_matmul_input_transposes(%arg0: tensor<4x2xf32>, %arg1: tensor<3x4xf32>) -> tensor<1x2x3xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %lhs_shape = tosa.const_shape values(dense<[1, 2, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %rhs_shape = tosa.const_shape values(dense<[1, 4, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %lhs_transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<4x2xf32>) -> tensor<2x4xf32>
  %lhs = tosa.reshape %lhs_transpose, %lhs_shape : (tensor<2x4xf32>, !tosa.shape<3>) -> tensor<1x2x4xf32>
  %rhs_transpose = tosa.transpose %arg1 perms([1, 0]) : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %rhs = tosa.reshape %rhs_transpose, %rhs_shape : (tensor<4x3xf32>, !tosa.shape<3>) -> tensor<1x4x3xf32>
  %result = tosa.matmul %lhs, %rhs, %zero, %zero : (tensor<1x2x4xf32>, tensor<1x4x3xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x3xf32>
  return %result : tensor<1x2x3xf32>
}

// -----

// The consumer need not be matmul, and units may be inserted at any position.
// CHECK-LABEL: @propagate_multiple_unit_dimensions
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x2x1x3x4x1xi32>
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %[[RESHAPE]] perms([0, 4, 2, 1, 3, 5]) : (tensor<1x2x1x3x4x1xi32>) -> tensor<1x4x1x2x3x1xi32>
// CHECK: return %[[TRANSPOSE]]
func.func @propagate_multiple_unit_dimensions(%arg0: tensor<2x3x4xi32>) -> tensor<1x4x1x2x3x1xi32> {
  %transpose = tosa.transpose %arg0 perms([2, 0, 1]) : (tensor<2x3x4xi32>) -> tensor<4x2x3xi32>
  %shape = tosa.const_shape values(dense<[1, 4, 1, 2, 3, 1]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x2x3xi32>, !tosa.shape<6>) -> tensor<1x4x1x2x3x1xi32>
  return %reshape : tensor<1x4x1x2x3x1xi32>
}

// -----

// Existing unit dimensions must still participate in the original permutation.
// CHECK-LABEL: @propagate_with_existing_unit_dimension
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x2x1x1x3x1xf32>
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %[[RESHAPE]] perms([0, 4, 2, 1, 3, 5]) : (tensor<1x2x1x1x3x1xf32>) -> tensor<1x3x1x2x1x1xf32>
// CHECK: return %[[TRANSPOSE]]
func.func @propagate_with_existing_unit_dimension(%arg0: tensor<2x1x3xf32>) -> tensor<1x3x1x2x1x1xf32> {
  %transpose = tosa.transpose %arg0 perms([2, 0, 1]) : (tensor<2x1x3xf32>) -> tensor<3x2x1xf32>
  %shape = tosa.const_shape values(dense<[1, 3, 1, 2, 1, 1]> : tensor<6xindex>) : () -> !tosa.shape<6>
  %reshape = tosa.reshape %transpose, %shape : (tensor<3x2x1xf32>, !tosa.shape<6>) -> tensor<1x3x1x2x1x1xf32>
  return %reshape : tensor<1x3x1x2x1x1xf32>
}

// -----

// Propagation through elementwise operations can expose the transpose pattern.
// CHECK-LABEL: @propagate_through_transpose_and_cast
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x3x4xf16>
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %[[RESHAPE]] perms([0, 2, 1])
// CHECK: %[[CAST:.*]] = tosa.cast %[[TRANSPOSE]]{{.*}} : (tensor<1x4x3xf16>) -> tensor<1x4x3xf32>
// CHECK: return %[[CAST]]
func.func @propagate_through_transpose_and_cast(%arg0: tensor<3x4xf16>) -> tensor<1x4x3xf32> {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<3x4xf16>) -> tensor<4x3xf16>
  %cast = tosa.cast %transpose : (tensor<4x3xf16>) -> tensor<4x3xf32>
  %shape = tosa.const_shape values(dense<[1, 4, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %cast, %shape : (tensor<4x3xf32>, !tosa.shape<3>) -> tensor<1x4x3xf32>
  return %reshape : tensor<1x4x3xf32>
}

// -----

// Moving the expansion before the transpose lets inverse reshapes cancel.
// CHECK-LABEL: @fold_reshape_before_transpose
// CHECK-NOT: tosa.reshape
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([0, 2, 1])
// CHECK-NOT: tosa.reshape
// CHECK: return %[[TRANSPOSE]]
func.func @fold_reshape_before_transpose(%arg0: tensor<1x3x4xf32>) -> tensor<1x4x3xf32> {
  %input_shape = tosa.const_shape values(dense<[3, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %input = tosa.reshape %arg0, %input_shape : (tensor<1x3x4xf32>, !tosa.shape<2>) -> tensor<3x4xf32>
  %transpose = tosa.transpose %input perms([1, 0]) : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %shape = tosa.const_shape values(dense<[1, 4, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x3xf32>, !tosa.shape<3>) -> tensor<1x4x3xf32>
  return %reshape : tensor<1x4x3xf32>
}

// -----

// A shared reshape can be replaced without duplicating the transpose.
// CHECK-LABEL: @propagate_shared_transpose_reshape_result
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x3x4xf32>
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %[[RESHAPE]] perms([0, 2, 1])
// CHECK-NOT: tosa.transpose
// CHECK: return %[[TRANSPOSE]], %[[TRANSPOSE]]
func.func @propagate_shared_transpose_reshape_result(%arg0: tensor<3x4xf32>) -> (tensor<1x4x3xf32>, tensor<1x4x3xf32>) {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %shape = tosa.const_shape values(dense<[1, 4, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x3xf32>, !tosa.shape<3>) -> tensor<1x4x3xf32>
  return %reshape, %reshape : tensor<1x4x3xf32>, tensor<1x4x3xf32>
}

// -----

// Keep the original chain when the transpose has another user.
// CHECK-LABEL: @keep_shared_transpose
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([1, 0])
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[TRANSPOSE]]{{.*}} -> tensor<1x4x3xf32>
// CHECK: return %[[RESHAPE]], %[[TRANSPOSE]]
func.func @keep_shared_transpose(%arg0: tensor<3x4xf32>) -> (tensor<1x4x3xf32>, tensor<4x3xf32>) {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %shape = tosa.const_shape values(dense<[1, 4, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x3xf32>, !tosa.shape<3>) -> tensor<1x4x3xf32>
  return %reshape, %transpose : tensor<1x4x3xf32>, tensor<4x3xf32>
}

// -----

// Sparse encodings depend on rank and cannot be cloned to the expanded shape.
#enc2 = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
#enc3 = #sparse_tensor.encoding<{ map = (d0, d1, d2) -> (d0 : dense, d1 : dense, d2 : compressed) }>

// CHECK-LABEL: @keep_encoded_transpose
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([1, 0])
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[TRANSPOSE]]{{.*}} -> tensor<1x4x3xf32,
// CHECK: return %[[RESHAPE]]
func.func @keep_encoded_transpose(%arg0: tensor<3x4xf32, #enc2>) -> tensor<1x4x3xf32, #enc3> {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<3x4xf32, #enc2>) -> tensor<4x3xf32, #enc2>
  %shape = tosa.const_shape values(dense<[1, 4, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x3xf32, #enc2>, !tosa.shape<3>) -> tensor<1x4x3xf32, #enc3>
  return %reshape : tensor<1x4x3xf32, #enc3>
}

// -----

// Splitting a non-unit dimension requires a more general rewrite.
// CHECK-LABEL: @keep_transpose_non_unit_expansion
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([1, 0])
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[TRANSPOSE]]{{.*}} -> tensor<2x2x6xf32>
// CHECK: return %[[RESHAPE]]
func.func @keep_transpose_non_unit_expansion(%arg0: tensor<6x4xf32>) -> tensor<2x2x6xf32> {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<6x4xf32>) -> tensor<4x6xf32>
  %shape = tosa.const_shape values(dense<[2, 2, 6]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x6xf32>, !tosa.shape<3>) -> tensor<2x2x6xf32>
  return %reshape : tensor<2x2x6xf32>
}

// -----

// A higher rank alone does not imply that only unit dimensions were inserted.
// CHECK-LABEL: @keep_transpose_reassociated_unit_dimensions
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([1, 0])
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[TRANSPOSE]]{{.*}} -> tensor<1x2x6xf32>
// CHECK: return %[[RESHAPE]]
func.func @keep_transpose_reassociated_unit_dimensions(%arg0: tensor<3x4xf32>) -> tensor<1x2x6xf32> {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %shape = tosa.const_shape values(dense<[1, 2, 6]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x3xf32>, !tosa.shape<3>) -> tensor<1x2x6xf32>
  return %reshape : tensor<1x2x6xf32>
}

// -----

// CHECK-LABEL: @keep_transpose_same_rank_reshape
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([1, 0])
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[TRANSPOSE]]{{.*}} -> tensor<2x6xf32>
// CHECK: return %[[RESHAPE]]
func.func @keep_transpose_same_rank_reshape(%arg0: tensor<3x4xf32>) -> tensor<2x6xf32> {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %shape = tosa.const_shape values(dense<[2, 6]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x3xf32>, !tosa.shape<2>) -> tensor<2x6xf32>
  return %reshape : tensor<2x6xf32>
}

// -----

// CHECK-LABEL: @keep_transpose_collapsing_reshape
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([1, 0, 2])
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[TRANSPOSE]]{{.*}} -> tensor<6x4xf32>
// CHECK: return %[[RESHAPE]]
func.func @keep_transpose_collapsing_reshape(%arg0: tensor<2x3x4xf32>) -> tensor<6x4xf32> {
  %transpose = tosa.transpose %arg0 perms([1, 0, 2]) : (tensor<2x3x4xf32>) -> tensor<3x2x4xf32>
  %shape = tosa.const_shape values(dense<[6, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %reshape = tosa.reshape %transpose, %shape : (tensor<3x2x4xf32>, !tosa.shape<2>) -> tensor<6x4xf32>
  return %reshape : tensor<6x4xf32>
}

// -----

// CHECK-LABEL: @keep_transpose_dynamic_input
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([1, 0])
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[TRANSPOSE]]{{.*}} -> tensor<1x4x3xf32>
// CHECK: return %[[RESHAPE]]
func.func @keep_transpose_dynamic_input(%arg0: tensor<?x4xf32>) -> tensor<1x4x3xf32> {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<?x4xf32>) -> tensor<4x?xf32>
  %shape = tosa.const_shape values(dense<[1, 4, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x?xf32>, !tosa.shape<3>) -> tensor<1x4x3xf32>
  return %reshape : tensor<1x4x3xf32>
}

// -----

// CHECK-LABEL: @keep_transpose_dynamic_result
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([1, 0])
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[TRANSPOSE]]{{.*}} -> tensor<1x4x?xf32>
// CHECK: return %[[RESHAPE]]
func.func @keep_transpose_dynamic_result(%arg0: tensor<3x4xf32>) -> tensor<1x4x?xf32> {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %shape = tosa.const_shape values(dense<[1, 4, -1]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x3xf32>, !tosa.shape<3>) -> tensor<1x4x?xf32>
  return %reshape : tensor<1x4x?xf32>
}

// -----

// Block-scaled tensors have extra shape and permutation restrictions.
// CHECK-LABEL: @keep_block_scaled_transpose
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %arg0 perms([1, 0, 2])
// CHECK: %[[RESHAPE:.*]] = tosa.reshape %[[TRANSPOSE]]{{.*}} -> tensor<1x3x2x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>
// CHECK: return %[[RESHAPE]]
func.func @keep_block_scaled_transpose(%arg0: tensor<2x3x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>) -> tensor<1x3x2x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>> {
  %transpose = tosa.transpose %arg0 perms([1, 0, 2]) : (tensor<2x3x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>) -> tensor<3x2x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>
  %shape = tosa.const_shape values(dense<[1, 3, 2, 32]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %reshape = tosa.reshape %transpose, %shape : (tensor<3x2x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>, !tosa.shape<4>) -> tensor<1x3x2x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>
  return %reshape : tensor<1x3x2x32x!tosa.block_scaled<BLOCK_SHAPE_32:f8E8M0FNU:f4E2M1FN>>
}

// -----

// Moving the expansion before the first transpose exposes an inverse pair
// through CAST and TANH. Reshape reduction followed by transpose reduction is
// sufficient; an initial transpose reduction gives the same result.
// PIPELINE-LABEL: @cancel_transposes_exposed_by_expansion(
// PIPELINE-NOT: tosa.transpose
// PIPELINE: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x3x4xf16>
// PIPELINE-NEXT: %[[CAST:.*]] = tosa.cast %[[RESHAPE]] : (tensor<1x3x4xf16>) -> tensor<1x3x4xf32>
// PIPELINE-NEXT: %[[TANH:.*]] = tosa.tanh %[[CAST]]
// PIPELINE-NEXT: return %[[TANH]]
func.func @cancel_transposes_exposed_by_expansion(%arg0: tensor<3x4xf16>) -> tensor<1x3x4xf32> {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<3x4xf16>) -> tensor<4x3xf16>
  %cast = tosa.cast %transpose : (tensor<4x3xf16>) -> tensor<4x3xf32>
  %shape = tosa.const_shape values(dense<[1, 4, 3]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %cast, %shape : (tensor<4x3xf32>, !tosa.shape<3>) -> tensor<1x4x3xf32>
  %tanh = tosa.tanh %reshape : (tensor<1x4x3xf32>) -> tensor<1x4x3xf32>
  %result = tosa.transpose %tanh perms([0, 2, 1]) : (tensor<1x4x3xf32>) -> tensor<1x3x4xf32>
  return %result : tensor<1x3x4xf32>
}

// -----

// The same ordering also removes inverse transposes that were already
// reducible before the expansion was propagated.
// PIPELINE-LABEL: @cancel_transposes_before_expansion(
// PIPELINE-NOT: tosa.transpose
// PIPELINE: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x3x4xf32>
// PIPELINE-NEXT: %[[TANH:.*]] = tosa.tanh %[[RESHAPE]]
// PIPELINE-NEXT: return %[[TANH]]
func.func @cancel_transposes_before_expansion(%arg0: tensor<3x4xf32>) -> tensor<1x3x4xf32> {
  %transpose = tosa.transpose %arg0 perms([1, 0]) : (tensor<3x4xf32>) -> tensor<4x3xf32>
  %tanh = tosa.tanh %transpose : (tensor<4x3xf32>) -> tensor<4x3xf32>
  %inverse = tosa.transpose %tanh perms([1, 0]) : (tensor<4x3xf32>) -> tensor<3x4xf32>
  %shape = tosa.const_shape values(dense<[1, 3, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %inverse, %shape : (tensor<3x4xf32>, !tosa.shape<3>) -> tensor<1x3x4xf32>
  return %reshape : tensor<1x3x4xf32>
}

// -----

// Transpose reduction can fold the transpose into the newly expanded vector
// reshape. It does not move the reshape back after the transpose.
// PIPELINE-LABEL: @fold_transpose_into_expanded_vector(
// PIPELINE-NOT: tosa.transpose
// PIPELINE: %[[RESHAPE:.*]] = tosa.reshape %arg0{{.*}} -> tensor<1x4x1xf32>
// PIPELINE-NEXT: return %[[RESHAPE]]
func.func @fold_transpose_into_expanded_vector(%arg0: tensor<4xf32>) -> tensor<1x4x1xf32> {
  %input_shape = tosa.const_shape values(dense<[1, 4]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %input = tosa.reshape %arg0, %input_shape : (tensor<4xf32>, !tosa.shape<2>) -> tensor<1x4xf32>
  %transpose = tosa.transpose %input perms([1, 0]) : (tensor<1x4xf32>) -> tensor<4x1xf32>
  %shape = tosa.const_shape values(dense<[1, 4, 1]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %reshape = tosa.reshape %transpose, %shape : (tensor<4x1xf32>, !tosa.shape<3>) -> tensor<1x4x1xf32>
  return %reshape : tensor<1x4x1xf32>
}
