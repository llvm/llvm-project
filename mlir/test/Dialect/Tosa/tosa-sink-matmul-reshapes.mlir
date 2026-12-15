// RUN: mlir-opt --verify-each --pass-pipeline="builtin.module(func.func(tosa-sink-matmul-reshapes),canonicalize,cse)" -split-input-file %s | FileCheck %s
// RUN: mlir-opt --verify-each --pass-pipeline="builtin.module(func.func(tosa-sink-matmul-reshapes,tosa-sink-matmul-reshapes),canonicalize,cse)" -split-input-file %s | FileCheck %s
// RUN: mlir-opt --verify-each --pass-pipeline="builtin.module(func.func(tosa-reduce-reshapes),canonicalize,cse)" -split-input-file %s | FileCheck %s --check-prefix=EXISTING

// The existing reshape pass cannot move this same-rank reshape forward.
// EXISTING-LABEL: func.func @unary(
// EXISTING: %[[M:.*]] = tosa.matmul
// EXISTING: %[[R:.*]] = tosa.reshape %[[M]]{{.*}} -> tensor<2x3x8xf32>
// EXISTING: %[[Y:.*]] = tosa.sigmoid %[[R]]
// EXISTING: return %[[Y]]
// CHECK-LABEL: func.func @unary(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK: %[[Y:.*]] = tosa.sigmoid %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// CHECK: return %[[R]]
func.func @unary(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.sigmoid %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// Negate's zero points remain rank-one scalar tensors in the flat layout.
// CHECK-LABEL: func.func @negate_float(
// CHECK: %[[ZERO:.*]] = tosa.const values(dense<0.000000e+00> : tensor<1xf32>)
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[Y:.*]] = tosa.negate %[[M]], %[[ZERO]], %[[ZERO]] : (tensor<1x6x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// CHECK-NEXT: return %[[R]]
func.func @negate_float(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.negate %r, %zero, %zero : (tensor<2x3x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// Preserve distinct input and output zero-point operands for integer negate.
// CHECK-LABEL: func.func @negate_integer(
// CHECK-SAME: %[[INPUT_ZP:[^:]+]]: tensor<1xi32>, %[[OUTPUT_ZP:[^:]+]]: tensor<1xi32>
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[Y:.*]] = tosa.negate %[[M]], %[[INPUT_ZP]], %[[OUTPUT_ZP]] : (tensor<1x6x8xi32>, tensor<1xi32>, tensor<1xi32>) -> tensor<1x6x8xi32>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xi32>
// CHECK-NEXT: return %[[R]]
func.func @negate_integer(%x: tensor<1x6x4xi8>, %w: tensor<1x4x8xi8>, %input_zp: tensor<1xi32>, %output_zp: tensor<1xi32>) -> tensor<2x3x8xi32> {
  %zero = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xi8>, tensor<1x4x8xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x6x8xi32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xi32>, !tosa.shape<3>) -> tensor<2x3x8xi32>
  %y = tosa.negate %r, %input_zp, %output_zp : (tensor<2x3x8xi32>, tensor<1xi32>, tensor<1xi32>) -> tensor<2x3x8xi32>
  return %y : tensor<2x3x8xi32>
}

// -----

// EXISTING-LABEL: func.func @two_projections(
// EXISTING: %[[M0:.*]] = tosa.matmul
// EXISTING: %[[R0:.*]] = tosa.reshape %[[M0]]
// EXISTING: %[[M1:.*]] = tosa.matmul
// EXISTING: %[[R1:.*]] = tosa.reshape %[[M1]]
// EXISTING: %[[A:.*]] = tosa.sigmoid %[[R0]]
// EXISTING: tosa.mul %[[A]], %[[R1]]
// CHECK-LABEL: func.func @two_projections(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[M1:.*]] = tosa.matmul
// CHECK-NEXT: %[[A:.*]] = tosa.sigmoid %[[M]]
// CHECK-NEXT: %[[Y:.*]] = tosa.mul %[[A]], %[[M1]], %{{.*}} : (tensor<1x6x8xf32>, tensor<1x6x8xf32>, tensor<1xi8>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// CHECK-NEXT: return %[[R]]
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

// CHECK-LABEL: func.func @fanout(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK: %[[R:.*]] = tosa.reshape %[[M]]
// CHECK: %[[A:.*]] = tosa.sigmoid %[[M]]
// CHECK: %[[Y:.*]] = tosa.mul %[[M]], %[[A]]
// CHECK: %[[OUT:.*]] = tosa.reshape %[[Y]]
// CHECK: return %[[R]], %[[OUT]]
func.func @fanout(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> (tensor<2x3x8xf32>, tensor<2x3x8xf32>) {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %a = tosa.sigmoid %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %shift = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %y = tosa.mul %r, %a, %shift : (tensor<2x3x8xf32>, tensor<2x3x8xf32>, tensor<1xi8>) -> tensor<2x3x8xf32>
  return %r, %y : tensor<2x3x8xf32>, tensor<2x3x8xf32>
}

// -----

// CHECK-LABEL: func.func @scalar(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK: %[[Y:.*]] = tosa.add %[[M]], %{{.*}} : (tensor<1x6x8xf32>, tensor<1x1x1xf32>) -> tensor<1x6x8xf32>
// CHECK: tosa.reshape %[[Y]]
func.func @scalar(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<1x1x1xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x3x8xf32>, tensor<1x1x1xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// CHECK-LABEL: func.func @channel(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK: %[[Y:.*]] = tosa.add %[[M]], %{{.*}} : (tensor<1x6x8xf32>, tensor<1x1x8xf32>) -> tensor<1x6x8xf32>
// CHECK: tosa.reshape %[[Y]]
func.func @channel(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<1x1x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x3x8xf32>, tensor<1x1x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// CHECK-LABEL: func.func @batch_broadcast(
// CHECK: %[[R:.*]] = tosa.reshape
// CHECK: tosa.add %[[R]], %{{.*}} : (tensor<2x3x8xf32>
func.func @batch_broadcast(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<2x1x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x3x8xf32>, tensor<2x1x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// CHECK-LABEL: func.func @row_broadcast(
// CHECK: %[[R:.*]] = tosa.reshape
// CHECK: tosa.add %[[R]], %{{.*}} : (tensor<2x3x8xf32>
func.func @row_broadcast(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<1x3x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x3x8xf32>, tensor<1x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// CHECK-LABEL: func.func @unmatched_full_tensor(
// CHECK: %[[R:.*]] = tosa.reshape
// CHECK: tosa.add %[[R]], %{{.*}} : (tensor<2x3x8xf32>
func.func @unmatched_full_tensor(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<2x3x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x3x8xf32>, tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// CHECK-LABEL: func.func @not_a_projection(
// CHECK: %[[R:.*]] = tosa.reshape
// CHECK: tosa.sigmoid %[[R]] : (tensor<2x3x8xf32>)
func.func @not_a_projection(%m: tensor<1x6x8xf32>) -> tensor<2x3x8xf32> {
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.sigmoid %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// CHECK-LABEL: func.func @changed_channels(
// CHECK: %[[R:.*]] = tosa.reshape
// CHECK: tosa.sigmoid %[[R]] : (tensor<2x6x4xf32>)
func.func @changed_channels(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<2x6x4xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 6, 4]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x6x4xf32>
  %y = tosa.sigmoid %r : (tensor<2x6x4xf32>) -> tensor<2x6x4xf32>
  return %y : tensor<2x6x4xf32>
}

// -----

// CHECK-LABEL: func.func @identity_b1(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NOT: tosa.reshape
// CHECK: %[[Y:.*]] = tosa.sigmoid %[[M]]
// CHECK-NEXT: return %[[Y]]
func.func @identity_b1(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<1x6x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[1, 6, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<1x6x8xf32>
  %y = tosa.sigmoid %r : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
  return %y : tensor<1x6x8xf32>
}

// -----

// CHECK-LABEL: func.func @reduction_boundary(
// CHECK: %[[R:.*]] = tosa.reshape
// CHECK: tosa.reduce_sum %[[R]]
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
// EXISTING-LABEL: func.func @channel_rank4(
// EXISTING: %[[M:.*]] = tosa.matmul
// EXISTING: %[[R:.*]] = tosa.reshape %[[M]]{{.*}} -> tensor<2x1x3x8xf32>
// EXISTING: tosa.add %[[R]], %{{.*}} : (tensor<2x1x3x8xf32>, tensor<1x1x1x8xf32>)
// CHECK-LABEL: func.func @channel_rank4(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK: %[[BIAS:.*]] = tosa.reshape %arg2{{.*}} -> tensor<1x1x8xf32>
// CHECK: %[[Y:.*]] = tosa.add %[[M]], %[[BIAS]] : (tensor<1x6x8xf32>, tensor<1x1x8xf32>) -> tensor<1x6x8xf32>
// CHECK: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x1x3x8xf32>
// CHECK: return %[[R]]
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
// CHECK-LABEL: func.func @scalar_rank4(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK: %[[BIAS:.*]] = tosa.reshape %arg2{{.*}} -> tensor<1x1x1xf32>
// CHECK: %[[Y:.*]] = tosa.add %[[M]], %[[BIAS]] : (tensor<1x6x8xf32>, tensor<1x1x1xf32>) -> tensor<1x6x8xf32>
// CHECK: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x1x3x8xf32>
// CHECK: return %[[R]]
func.func @scalar_rank4(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<1x1x1x1xf32>) -> tensor<2x1x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 1, 3, 8]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<4>) -> tensor<2x1x3x8xf32>
  %y = tosa.add %r, %bias : (tensor<2x1x3x8xf32>, tensor<1x1x1x1xf32>) -> tensor<2x1x3x8xf32>
  return %y : tensor<2x1x3x8xf32>
}

// -----

// CHECK-LABEL: func.func @rank2(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[Y:.*]] = tosa.sigmoid %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<6x8xf32>
// CHECK-NEXT: return %[[R]]
func.func @rank2(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> tensor<6x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[6, 8]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<2>) -> tensor<6x8xf32>
  %y = tosa.sigmoid %r : (tensor<6x8xf32>) -> tensor<6x8xf32>
  return %y : tensor<6x8xf32>
}

// -----

// CHECK-LABEL: func.func @preserve_clamp_attributes(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[Y:.*]] = tosa.clamp %[[M]] min_val(-2.000000e+00 : f32) max_val(3.000000e+00 : f32) nan_mode<IGNORE> {test.tag = "preserved"} : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// CHECK-NEXT: return %[[R]]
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
// CHECK-LABEL: func.func @dynamic(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK: %[[R:.*]] = tosa.reshape %[[M]]{{.*}} -> tensor<2x?x8xf32>
// CHECK-NEXT: %[[Y:.*]] = tosa.sigmoid %[[R]] : (tensor<2x?x8xf32>) -> tensor<2x?x8xf32>
// CHECK-NEXT: return %[[Y]]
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
// CHECK-LABEL: func.func @batched_matmul(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK: %[[R:.*]] = tosa.reshape %[[M]]{{.*}} -> tensor<6x8xf32>
// CHECK-NEXT: %[[Y:.*]] = tosa.sigmoid %[[R]]
// CHECK-NEXT: return %[[Y]]
func.func @batched_matmul(%x: tensor<2x3x4xf32>, %w: tensor<2x4x8xf32>) -> tensor<6x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<2x3x4xf32>, tensor<2x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x3x8xf32>
  %shape = tosa.const_shape values(dense<[6, 8]> : tensor<2xindex>) : () -> !tosa.shape<2>
  %r = tosa.reshape %m, %shape : (tensor<2x3x8xf32>, !tosa.shape<2>) -> tensor<6x8xf32>
  %y = tosa.sigmoid %r : (tensor<6x8xf32>) -> tensor<6x8xf32>
  return %y : tensor<6x8xf32>
}

// -----

// CHECK-LABEL: func.func @sub_rhs(
// CHECK-SAME: %[[X:[^:]+]]: tensor<1x6x4xf32>, %[[W:[^:]+]]: tensor<1x4x8xf32>, %[[BIAS:[^:]+]]: tensor<1x1x8xf32>
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[Y:.*]] = tosa.sub %[[BIAS]], %[[M]] : (tensor<1x1x8xf32>, tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// CHECK-NEXT: return %[[R]]
func.func @sub_rhs(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>, %bias: tensor<1x1x8xf32>) -> tensor<2x3x8xf32> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %y = tosa.sub %bias, %r : (tensor<1x1x8xf32>, tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %y : tensor<2x3x8xf32>
}

// -----

// CHECK-LABEL: func.func @integer_mul_shift(
// CHECK-SAME: %[[X:[^:]+]]: tensor<1x6x4xi8>, %[[W:[^:]+]]: tensor<1x4x8xi8>, %[[SHIFT:[^:]+]]: tensor<1xi8>
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[Y:.*]] = tosa.mul %[[M]], %[[M]], %[[SHIFT]] : (tensor<1x6x8xi32>, tensor<1x6x8xi32>, tensor<1xi8>) -> tensor<1x6x8xi32>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xi32>
// CHECK-NEXT: return %[[R]]
func.func @integer_mul_shift(%x: tensor<1x6x4xi8>, %w: tensor<1x4x8xi8>, %shift: tensor<1xi8>) -> tensor<2x3x8xi32> {
  %zero = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xi8>, tensor<1x4x8xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x6x8xi32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xi32>, !tosa.shape<3>) -> tensor<2x3x8xi32>
  %y = tosa.mul %r, %r, %shift : (tensor<2x3x8xi32>, tensor<2x3x8xi32>, tensor<1xi8>) -> tensor<2x3x8xi32>
  return %y : tensor<2x3x8xi32>
}

// -----

// CHECK-LABEL: func.func @fp16(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[Y:.*]] = tosa.sigmoid %[[M]] : (tensor<1x6x8xf16>) -> tensor<1x6x8xf16>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf16>
// CHECK-NEXT: return %[[R]]
func.func @fp16(%x: tensor<1x6x4xf16>, %w: tensor<1x4x8xf16>) -> tensor<2x3x8xf16> {
  %zero = tosa.const values(dense<0.0> : tensor<1xf16>) : () -> tensor<1xf16>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf16>, tensor<1x4x8xf16>, tensor<1xf16>, tensor<1xf16>) -> tensor<1x6x8xf16>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf16>, !tosa.shape<3>) -> tensor<2x3x8xf16>
  %y = tosa.sigmoid %r : (tensor<2x3x8xf16>) -> tensor<2x3x8xf16>
  return %y : tensor<2x3x8xf16>
}

// -----

// Continue through a long epilogue and retry the merge after both branches have
// acquired flat views. A public use keeps the shorter branch's restored view.
// CHECK-LABEL: func.func @branched_chain(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[A:.*]] = tosa.sigmoid %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[PUBLIC:.*]] = tosa.reshape %[[A]]{{.*}} -> tensor<2x3x8xf32>
// CHECK-NEXT: %[[B:.*]] = tosa.tanh %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[C:.*]] = tosa.sin %[[B]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[D:.*]] = tosa.cos %[[C]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[E:.*]] = tosa.erf %[[D]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[SUM:.*]] = tosa.add %[[A]], %[[E]] : (tensor<1x6x8xf32>, tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[Y:.*]] = tosa.abs %[[SUM]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// CHECK-NEXT: return %[[PUBLIC]], %[[R]]
func.func @branched_chain(%x: tensor<1x6x4xf32>, %w: tensor<1x4x8xf32>) -> (tensor<2x3x8xf32>, tensor<2x3x8xf32>) {
  %zero = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
  %m = tosa.matmul %x, %w, %zero, %zero : (tensor<1x6x4xf32>, tensor<1x4x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x6x8xf32>
  %shape = tosa.const_shape values(dense<[2, 3, 8]> : tensor<3xindex>) : () -> !tosa.shape<3>
  %r = tosa.reshape %m, %shape : (tensor<1x6x8xf32>, !tosa.shape<3>) -> tensor<2x3x8xf32>
  %a = tosa.sigmoid %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %b = tosa.tanh %r : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %c = tosa.sin %b : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %d = tosa.cos %c : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %e = tosa.erf %d : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %sum = tosa.add %a, %e : (tensor<2x3x8xf32>, tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  %y = tosa.abs %sum : (tensor<2x3x8xf32>) -> tensor<2x3x8xf32>
  return %a, %y : tensor<2x3x8xf32>, tensor<2x3x8xf32>
}

// -----

// Seed restoring reshapes after an already flat elementwise tail as well.
// CHECK-LABEL: func.func @existing_flat_tail(
// CHECK: %[[M:.*]] = tosa.matmul
// CHECK-NEXT: %[[A:.*]] = tosa.sigmoid %[[M]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[B:.*]] = tosa.tanh %[[A]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[Y:.*]] = tosa.sin %[[B]] : (tensor<1x6x8xf32>) -> tensor<1x6x8xf32>
// CHECK-NEXT: %[[R:.*]] = tosa.reshape %[[Y]]{{.*}} -> tensor<2x3x8xf32>
// CHECK-NEXT: return %[[R]]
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
