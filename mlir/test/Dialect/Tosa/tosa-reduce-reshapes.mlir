// RUN: mlir-opt --split-input-file --verify-each --tosa-reduce-reshapes %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
// RUN: mlir-opt --verify-each --pass-pipeline="builtin.module(func.func(tosa-reduce-reshapes{prefer-flat-matmul-epilogues=true}),canonicalize,cse)" -split-input-file %s | FileCheck %s --check-prefix=FLAT
// RUN: mlir-opt --verify-each --pass-pipeline="builtin.module(func.func(tosa-reduce-reshapes{prefer-flat-matmul-epilogues=true},tosa-reduce-reshapes{prefer-flat-matmul-epilogues=true}),canonicalize,cse)" -split-input-file %s | FileCheck %s --check-prefix=FLAT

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

// Backward reduction alone cannot move this same-rank reshape forward.
// DEFAULT-LABEL: func.func @unary(
// DEFAULT: %[[M:.*]] = tosa.matmul
// DEFAULT: %[[R:.*]] = tosa.reshape %[[M]]{{.*}} -> tensor<2x3x8xf32>
// DEFAULT: %[[Y:.*]] = tosa.sigmoid %[[R]]
// DEFAULT: return %[[Y]]
// FLAT-LABEL: func.func @unary(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT: %[[Y:.*]] = tosa.sigmoid %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// FLAT: return %[[R]]
func.func @unary(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.sigmoid %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// Preserve distinct input and output zero-point operands for integer negate.
// FLAT-LABEL: func.func @negate_integer(
// FLAT-SAME: %[[INPUT_ZP:[^:]+]]: tensor<1xi32>, %[[OUTPUT_ZP:[^:]+]]: tensor<1xi32>
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT-NEXT: %[[Y:.*]] = tosa.negate %[[M]], %[[INPUT_ZP]], %[[OUTPUT_ZP]] : (tensor<1x6x8xi32>, tensor<1xi32>, tensor<1xi32>) -> tensor<1x6x8xi32>
// FLAT-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xi32>
// FLAT-NEXT: return %[[R]]
func.func @negate_integer(%x: tensor<1x6x4xi8>, %w: tensor<1x4x8xi8>, %input_zp: tensor<1xi32>, %output_zp: tensor<1xi32>) -> tensor<2x3x8xi32> {
  %zero = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xi8>, tensor<1x4x8xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x6x8xi32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xi32>, !tosa.shape<3>) -> tensor<2x3x8xi32>
  %y = tosa.negate %r, %input_zp, %output_zp : (tensor<2x3x8xi32>, tensor<1xi32>, tensor<1xi32>) -> tensor<2x3x8xi32>
  return %y : tensor<2x3x8xi32>
}

// -----

// DEFAULT-LABEL: func.func @two_projections(
// DEFAULT: %[[M0:.*]] = tosa.matmul
// DEFAULT: %[[R0:.*]] = tosa.reshape %[[M0]]
// DEFAULT: %[[M1:.*]] = tosa.matmul
// DEFAULT: %[[R1:.*]] = tosa.reshape %[[M1]]
// DEFAULT: %[[A:.*]] = tosa.sigmoid %[[R0]]
// DEFAULT: tosa.mul %[[A]], %[[R1]]
// FLAT-LABEL: func.func @two_projections(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT-NEXT: %[[M1:.*]] = tosa.matmul
// FLAT-NEXT: %[[A:.*]] = tosa.sigmoid %[[M]]
// FLAT-NEXT: %[[Y:.*]] = tosa.mul %[[A]], %[[M1]], %{{.*}} : (tensor<1x6x8xf32>, tensor<1x6x8xf32>, tensor<1xi8>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// FLAT-NEXT: return %[[R]]
func.func @two_projections(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %w1: tensor<1x4x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %m1 = tosa.matmul %x, %w1, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %r1 = tosa.reshape %m1, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %a = tosa.sigmoid %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %shift = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %y = tosa.mul %a, %r1, %shift : (tensor<2x3x8xf32>, tensor<2x3x8xf32>, tensor<1xi8>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// FLAT-LABEL: func.func @batch_broadcast(
// FLAT: %[[R:.*]] = tosa.reshape
// FLAT: tosa.add %[[R]], %{{.*}} : (tensor<2x3x8xf32>
func.func @batch_broadcast(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<2x1x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x3x8xf32>, tensor<2x1x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// FLAT-LABEL: func.func @row_broadcast(
// FLAT: %[[R:.*]] = tosa.reshape
// FLAT: tosa.add %[[R]], %{{.*}} : (tensor<2x3x8xf32>
func.func @row_broadcast(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<1x3x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x3x8xf32>, tensor<1x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// FLAT-LABEL: func.func @unmatched_full_tensor(
// FLAT: %[[R:.*]] = tosa.reshape
// FLAT: tosa.add %[[R]], %{{.*}} : (tensor<2x3x8xf32>
func.func @unmatched_full_tensor(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<2x3x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x3x8xf32>, tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// FLAT-LABEL: func.func @not_a_projection(
// FLAT: %[[R:.*]] = tosa.reshape
// FLAT: tosa.sigmoid %[[R]] : (tensor<2x3x8xf32>)
func.func @not_a_projection(%m: tensor<1x6x8xf32>) -> tensor<2x3x8xf32> {
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.sigmoid %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// FLAT-LABEL: func.func @changed_channels(
// FLAT: %[[R:.*]] = tosa.reshape
// FLAT: tosa.sigmoid %[[R]] : (tensor<2x6x4xf32>)
func.func @changed_channels(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<2x6x4xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 6, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x6x4xf32>
  %y = tosa.sigmoid %r : (tensor<2x6x4xf32>) -> tensor<2x6x4xf32>
  return %y : tensor<2x6x4xf32>
}

// -----

// FLAT-LABEL: func.func @reduction_boundary(
// FLAT: %[[R:.*]] = tosa.reshape
// FLAT: tosa.reduce_sum %[[R]]
func.func @reduction_boundary(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<2x1x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.reduce_sum %r axis(1) : (tensor<2x3x8xf32>) -> tensor<2x1x8xf32>
  return %y : tensor<2x1x8xf32>
}

// -----

// Flatten the broadcast operand as well when restoring a higher-rank batch.
// DEFAULT-LABEL: func.func @channel_rank4(
// DEFAULT: %[[M:.*]] = tosa.matmul
// DEFAULT: %[[R:.*]] = tosa.reshape %[[M]]{{.*}} -> tensor<2x1x3x8xf32>
// DEFAULT: tosa.add %[[R]], %{{.*}} : (tensor<2x1x3x8xf32>, tensor<1x1x1x8xf32>)
// FLAT-LABEL: func.func @channel_rank4(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT: %[[BIAS:.*]] = tosa.reshape %arg2{{.*}} -> tensor<1x1x8xf32>
// FLAT: %[[Y:.*]] = tosa.add %[[M]], %[[BIAS]] : (tensor<1x6x8xf32>, tensor<1x1x8xf32>) -> tensor<1x6x8xf32>
// FLAT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x1x3x8xf32>
// FLAT: return %[[R]]
func.func @channel_rank4(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<1x1x1x8xf32>) -> tensor<2x1x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 1, 3, 8]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<4>) -> tensor<2x1x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x1x3x8xf32>, tensor<1x1x1x8xf32>) -> tensor<2x1x3x8xf32>
  return %y : tensor<2x1x3x8xf32>
}

// -----

// Flatten the broadcast operand as well when restoring a higher-rank batch.
// FLAT-LABEL: func.func @scalar_rank4(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT: %[[BIAS:.*]] = tosa.reshape %arg2{{.*}} -> tensor<1x1x1xf32>
// FLAT: %[[Y:.*]] = tosa.add %[[M]], %[[BIAS]] : (tensor<1x6x8xf32>, tensor<1x1x1xf32>) -> tensor<1x6x8xf32>
// FLAT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x1x3x8xf32>
// FLAT: return %[[R]]
func.func @scalar_rank4(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<1x1x1x1xf32>) -> tensor<2x1x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 1, 3, 8]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<4>) -> tensor<2x1x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x1x3x8xf32>, tensor<1x1x1x1xf32>) -> tensor<2x1x3x8xf32>
  return %y : tensor<2x1x3x8xf32>
}

// -----

// FLAT-LABEL: func.func @rank2(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT-NEXT: %[[Y:.*]] = tosa.sigmoid %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<6x8xf32>
// FLAT-NEXT: return %[[R]]
func.func @rank2(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<6x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[6, 8]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<2>) -> tensor<6x8xf32>
  %y = tosa.sigmoid %r : (tensor<6x8xf32>) -> tensor<6x8xf32>
  return %y : tensor<6x8xf32>
}

// -----

// FLAT-LABEL: func.func @preserve_clamp_attributes(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT-NEXT: %[[Y:.*]] = tosa.clamp %[[M]] min_val(-2.000000e+00 : f32) max_val(3.000000e+00 : f32) nan_mode<IGNORE> {test.tag = "preserved"} : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// FLAT-NEXT: return %[[R]]
func.func @preserve_clamp_attributes(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.clamp %r min_val(-2.0 : f32) max_val(3.0 : f32) nan_mode<IGNORE> {test.tag = "preserved"} : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// A dynamic source or destination must not select a static flat layout.
// FLAT-LABEL: func.func @dynamic(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT: %[[R:.*]] = tosa.reshape %[[M]]{{.*}} -> tensor<2x?x8xf32>
// FLAT-NEXT: %[[Y:.*]] = tosa.sigmoid %[[R]] : (tensor<2x?x8xf32>) -> tensor<2x?x8xf32>
// FLAT-NEXT: return %[[Y]]
func.func @dynamic(%x: tensor<1x?x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<2x?x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x?x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x?x8xf32>
  %shape = tosa.const_shape values(dense<[2, -1, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x?x8xf32>, !tosa.shape<3>) -> tensor<2x?x8xf32>
  %y = tosa.sigmoid %r : (tensor<2x?x8xf32>) -> tensor<2x?x8xf32>
  return %y : tensor<2x?x8xf32>
}

// -----

// Do not mistake a genuinely batched matmul for the flattened layout.
// FLAT-LABEL: func.func @batched_matmul(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT: %[[R:.*]] = tosa.reshape %[[M]]{{.*}} -> tensor<6x8xf32>
// FLAT-NEXT: %[[Y:.*]] = tosa.sigmoid %[[R]]
// FLAT-NEXT: return %[[Y]]
func.func @batched_matmul(%x: tensor<2x3x4xf32>, %w: tensor<2x4x8xf32>) -> tensor<6x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<2x3x4xf32>, tensor<2x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x3x8xf32>
  %shape = tosa.const_shape values(dense<[6, 8]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %r = tosa.reshape %m, %shape : (tensor<2x3x8xf32>, !tosa.shape<2>) -> tensor<6x8xf32>
  %y = tosa.sigmoid %r : (tensor<6x8xf32>) -> tensor<6x8xf32>
  return %y : tensor<6x8xf32>
}

// -----

// FLAT-LABEL: func.func @sub_rhs(
// FLAT-SAME: %[[X:[^:]+]]: tensor<1x6x4xf32>, %[[W:[^:]+]]: tensor<1x4x8xf32>, %[[BIAS:[^:]+]]: tensor<1x1x8xf32>
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT-NEXT: %[[Y:.*]] = tosa.sub %[[BIAS]], %[[M]] : (tensor<1x1x8xf32>, tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// FLAT-NEXT: return %[[R]]
func.func @sub_rhs(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<1x1x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.sub %bias, %r : (tensor<1x1x8xf32>, tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// FLAT-LABEL: func.func @integer_mul_shift(
// FLAT-SAME: %[[X:[^:]+]]: tensor<1x6x4xi8>, %[[W:[^:]+]]: tensor<1x4x8xi8>, %[[SHIFT:[^:]+]]: tensor<1xi8>
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT-NEXT: %[[Y:.*]] = tosa.mul %[[M]], %[[M]], %[[SHIFT]] : (tensor<1x6x8xi32>, tensor<1x6x8xi32>, tensor<1xi8>) -> tensor<1x6x8xi32>
// FLAT-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xi32>
// FLAT-NEXT: return %[[R]]
func.func @integer_mul_shift(%x: tensor<1x6x4xi8>, %w: tensor<1x4x8xi8>, %shift: tensor<1xi8>) -> tensor<2x3x8xi32> {
  %zero = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xi8>, tensor<1x4x8xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x6x8xi32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xi32>, !tosa.shape<3>) -> tensor<2x3x8xi32>
  %y = tosa.mul %r, %r, %shift : (tensor<2x3x8xi32>, tensor<2x3x8xi32>, tensor<1xi8>) -> tensor<2x3x8xi32>
  return %y : tensor<2x3x8xi32>
}

// -----

// Continue through a long epilogue and retry the merge after both branches have
// acquired flat views. A public use keeps the shorter branch's restored view.
// FLAT-LABEL: func.func @branched_chain(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT-NEXT: %[[A:.*]] = tosa.sigmoid %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[PUBLIC:.*]] = tosa.reshape %[[A]]{{.*}} -> tensor<2x3x8xf32>
// FLAT-NEXT: %[[B:.*]] = tosa.tanh %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[C:.*]] = tosa.sin %[[B]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[SUM:.*]] = tosa.add %[[A]], %[[C]] : (tensor<1x6x8xf32>, tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[Y:.*]] = tosa.abs %[[SUM]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// FLAT-NEXT: return %[[PUBLIC]], %[[R]]
func.func @branched_chain(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> (tensor<2x3x8xf32>, tensor<2x3x8xf32>) {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %a = tosa.sigmoid %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %b = tosa.tanh %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %c = tosa.sin %b : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %sum = tosa.add %a, %c : (tensor<2x3x8xf32>, tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %y = tosa.abs %sum : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %a, %y : tensor<2x3x8xf32>, tensor<2x3x8xf32>
}

// -----

// Seed restoring reshapes after an already flat elementwise tail as well.
// FLAT-LABEL: func.func @existing_flat_tail(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT-NEXT: %[[A:.*]] = tosa.sigmoid %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[B:.*]] = tosa.tanh %[[A]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[Y:.*]] = tosa.sin %[[B]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// FLAT-NEXT: return %[[R]]
func.func @existing_flat_tail(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %a = tosa.sigmoid %m : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
  %b = tosa.tanh %a : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %b, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.sin %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// Backward reduction moves the rank-expanding reshape before ABS. The opt-in
// forward phase must then move it past both ABS and SIGMOID to keep the epilogue
// flat. Repeating the combined pass must preserve this final layout.
// DEFAULT-LABEL: func.func @rank_expanding_epilogue(
// DEFAULT: %[[M:.*]] = tosa.matmul
// DEFAULT-NEXT: %[[R:.*]] = tosa.reshape %[[M]]{{.*}} -> tensor<1x2x3x8xf32>
// DEFAULT-NEXT: %[[A:.*]] = tosa.abs %[[R]] : (tensor<1x2x3x8xf32>) -> tensor<1x2x3x8xf32>
// DEFAULT-NEXT: %[[Y:.*]] = tosa.sigmoid %[[A]] : (tensor<1x2x3x8xf32>) -> tensor<1x2x3x8xf32>
// DEFAULT-NEXT: return %[[Y]]
// FLAT-LABEL: func.func @rank_expanding_epilogue(
// FLAT: %[[M:.*]] = tosa.matmul
// FLAT-NEXT: %[[A:.*]] = tosa.abs %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[Y:.*]] = tosa.sigmoid %[[A]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// FLAT-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<1x2x3x8xf32>
// FLAT-NEXT: return %[[R]]
func.func @rank_expanding_epilogue(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<1x2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %a = tosa.abs %m : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[1, 2, 3, 8]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %r = tosa.reshape %a, %shape : (tensor<1x6x8xf32>, !tosa.shape<4>) -> tensor<1x2x3x8xf32>
  %y = tosa.sigmoid %r : (tensor<1x2x3x8xf32>) -> tensor<1x2x3x8xf32>
  return %y : tensor<1x2x3x8xf32>
}
