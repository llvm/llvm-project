// RUN: mlir-opt %s -transform-interpreter -split-input-file | FileCheck %s

///----------------------------------------------------------------------------------------
/// Tests for vectorization patterns for tensor.pad, i.e.
///   * transform.apply_patterns.linalg.pad_vectorization
///
/// These tests are meant os a lower granule than tests in
///   * pad-with-patterns.mlir.
/// The goal is to test specific patterns. To this end, some inputs already
/// contain Vector ops (on top of `tensor.pad`).
///----------------------------------------------------------------------------------------

///----------------------------------------------------------------------------------------
/// [Pattern: PadOpVectorizationWithTransferReadPattern]
///----------------------------------------------------------------------------------------
// CHECK-LABEL:   func.func @pad_and_transfer_read(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<5x6xf32>) -> vector<7x9xf32> {
// CHECK-DAG:       %[[C_0:.*]] = arith.constant 5.000000e+00 : f32
// CHECK-DAG:       %[[C_1:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C_2:.*]] = arith.constant 5 : index
// CHECK-DAG:       %[[C_3:.*]] = arith.constant 6 : index
// CHECK:           %[[MASK_0:.*]] = vector.create_mask %[[C_2]], %[[C_3]] : vector<7x9xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_0]] { vector.transfer_read %[[ARG0]]{{\[}}%[[C_1]], %[[C_1]]], %[[C_0]] {in_bounds = [true, true]} : tensor<5x6xf32>, vector<7x9xf32> } : vector<7x9xi1> -> vector<7x9xf32>
// CHECK:           return %[[RES]] : vector<7x9xf32>
func.func @pad_and_transfer_read(%arg0: tensor<5x6xf32>) -> vector<7x9xf32> {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5.0 : f32
  %c6 = arith.constant 6.0 : f32
  %0 = tensor.pad %arg0 low[0, 0] high[5, 7] {
    ^bb0(%arg1: index, %arg2: index):
      tensor.yield %c5 : f32
  } : tensor<5x6xf32> to tensor<10x13xf32>
  %1 = vector.transfer_read %0[%c0, %c0], %c6
      : tensor<10x13xf32>, vector<7x9xf32>
  return %1 : vector<7x9xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

// Preserve non-zero read indices and subtract them from the source dimensions
// when constructing the mask.

// CHECK-LABEL: func.func @pad_and_transfer_read_non_zero_indices(
//  CHECK-SAME:     %[[ARG0:.*]]: tensor<5x6xf32>) -> vector<7x9xf32>
//   CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : index
//   CHECK-DAG:   %[[C3:.*]] = arith.constant 3 : index
//   CHECK-DAG:   %[[PAD:.*]] = arith.constant 5.000000e+00 : f32
//   CHECK-DAG:   %[[C4:.*]] = arith.constant 4 : index
//       CHECK:   %[[MASK:.*]] = vector.create_mask %[[C4]], %[[C3]] : vector<7x9xi1>
//       CHECK:   %[[RES:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[ARG0]][%[[C1]], %[[C3]]], %[[PAD]] {in_bounds = [true, true]} : tensor<5x6xf32>, vector<7x9xf32> } : vector<7x9xi1> -> vector<7x9xf32>
//       CHECK:   return %[[RES]] : vector<7x9xf32>
func.func @pad_and_transfer_read_non_zero_indices(
    %arg0: tensor<5x6xf32>) -> vector<7x9xf32> {
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c5 = arith.constant 5.0 : f32
  %c6 = arith.constant 6.0 : f32
  %0 = tensor.pad %arg0 low[0, 0] high[5, 7] {
    ^bb0(%arg1: index, %arg2: index):
      tensor.yield %c5 : f32
  } : tensor<5x6xf32> to tensor<10x13xf32>
  %1 = vector.transfer_read %0[%c1, %c3], %c6
      : tensor<10x13xf32>, vector<7x9xf32>
  return %1 : vector<7x9xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

// The masked-off lanes take %c6, so the pad can't be folded into the read.

// CHECK-LABEL: func @negative_pad_and_transfer_read_in_vector_mask
//   CHECK-DAG:   %[[C6:.*]] = arith.constant 6.0
//       CHECK:   %[[PAD:.*]] = tensor.pad
//       CHECK:   vector.mask %{{.*}} { vector.transfer_read %[[PAD]][%{{.*}}, %{{.*}}], %[[C6]]
func.func @negative_pad_and_transfer_read_in_vector_mask(
    %arg0: tensor<5x6xf32>, %mask: vector<7x9xi1>) -> vector<7x9xf32> {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5.0 : f32
  %c6 = arith.constant 6.0 : f32
  %0 = tensor.pad %arg0 low[0, 0] high[5, 7] {
    ^bb0(%arg1: index, %arg2: index):
      tensor.yield %c5 : f32
  } : tensor<5x6xf32> to tensor<10x13xf32>
  %1 = vector.mask %mask {
    vector.transfer_read %0[%c0, %c0], %c6
        : tensor<10x13xf32>, vector<7x9xf32>
  } : vector<7x9xi1> -> vector<7x9xf32>
  return %1 : vector<7x9xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

///----------------------------------------------------------------------------------------
/// [Pattern: PadOpVectorizationWithTransferWritePattern]
///----------------------------------------------------------------------------------------
func.func private @make_vector() -> vector<7x9xf32>

// CHECK-LABEL:   func.func @pad_and_transfer_write_static_low_and_high(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<5x6xf32>) -> tensor<5x6xf32> {
// CHECK:           %[[C_6:.*]] = arith.constant 6 : index
// CHECK:           %[[C_5:.*]] = arith.constant 5 : index
// CHECK:           %[[C_0:.*]] = arith.constant 0 : index
// CHECK:           %[[VEC_0:.*]] = call @make_vector() : () -> vector<7x9xf32>
// CHECK:           %[[CREATE_MASK_0:.*]] = vector.create_mask %[[C_5]], %[[C_6]] : vector<7x9xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[CREATE_MASK_0]] { vector.transfer_write %[[VEC_0]], %[[ARG0]]{{\[}}%[[C_0]], %[[C_0]]] {in_bounds = [true, true]} : vector<7x9xf32>, tensor<5x6xf32> } : vector<7x9xi1> -> tensor<5x6xf32>
// CHECK:           return %[[RES]] : tensor<5x6xf32>
func.func @pad_and_transfer_write_static_low_and_high(
    %arg0: tensor<5x6xf32>) -> tensor<5x6xf32> {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5.0 : f32
  %0 = tensor.pad %arg0 low[0, 0] high[5, 7] {
    ^bb0(%arg2: index, %arg3: index):
      tensor.yield %c5 : f32
  } : tensor<5x6xf32> to tensor<10x13xf32>
  %1 = call @make_vector() : () -> vector<7x9xf32>
  %2 = vector.transfer_write %1, %0[%c0, %c0]
      : vector<7x9xf32>, tensor<10x13xf32>
  %3 = tensor.extract_slice %2[0, 0] [5, 6] [1, 1] : tensor<10x13xf32> to tensor<5x6xf32>
  return %3 : tensor<5x6xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

// Same as the test above, but with a mask - not supported

func.func private @make_vector() -> vector<7x9xf32>

// CHECK-LABEL:   func.func @negative_pad_and_transfer_write_static_low_and_high_with_mask(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<5x6xf32>,
// CHECK-SAME:      %[[ARG1:.*]]: vector<7x9xi1>) -> tensor<5x6xf32> {
// CHECK:           %[[PAD_0:.*]] = tensor.pad %[[ARG0]] low[0, 0] high[5, 7] {
// CHECK:           %[[VAL_2:.*]] = call @make_vector() : () -> vector<7x9xf32>
// CHECK:           %[[TRANSFER_WRITE_0:.*]] = vector.transfer_write %[[VAL_2]], %[[PAD_0]]
// CHECK:           %[[EXTRACT_SLICE_0:.*]] = tensor.extract_slice %[[TRANSFER_WRITE_0]]
// CHECK:           return %[[EXTRACT_SLICE_0]] : tensor<5x6xf32>
func.func @negative_pad_and_transfer_write_static_low_and_high_with_mask(
    %arg0: tensor<5x6xf32>, %mask: vector<7x9xi1>) -> tensor<5x6xf32> {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5.0 : f32
  %0 = tensor.pad %arg0 low[0, 0] high[5, 7] {
    ^bb0(%arg2: index, %arg3: index):
      tensor.yield %c5 : f32
  } : tensor<5x6xf32> to tensor<10x13xf32>
  %1 = call @make_vector() : () -> vector<7x9xf32>
  %2 = vector.transfer_write %1, %0[%c0, %c0], %mask
      : vector<7x9xf32>, tensor<10x13xf32>
  %3 = tensor.extract_slice %2[0, 0] [5, 6] [1, 1] : tensor<10x13xf32> to tensor<5x6xf32>
  return %3 : tensor<5x6xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

// Same as the test above, but masked - not supported

func.func private @make_vector() -> vector<7x9xf32>

// CHECK-LABEL:   func.func @negative_pad_and_transfer_write_static_low_and_high_masked(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<5x6xf32>,
// CHECK-SAME:      %[[ARG1:.*]]: vector<7x9xi1>) -> tensor<5x6xf32> {
// CHECK:           %[[PAD_0:.*]] = tensor.pad %[[ARG0]] low[0, 0] high[5, 7] {
// CHECK:           %[[VAL_2:.*]] = call @make_vector() : () -> vector<7x9xf32>
// CHECK:           %[[TRANSFER_WRITE_0:.*]] = vector.mask {{.*}} { vector.transfer_write %[[VAL_2]], %[[PAD_0]]
// CHECK:           %[[EXTRACT_SLICE_0:.*]] = tensor.extract_slice %[[TRANSFER_WRITE_0]]
// CHECK:           return %[[EXTRACT_SLICE_0]] : tensor<5x6xf32>
func.func @negative_pad_and_transfer_write_static_low_and_high_masked(
    %arg0: tensor<5x6xf32>, %mask: vector<7x9xi1>) -> tensor<5x6xf32> {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5.0 : f32
  %0 = tensor.pad %arg0 low[0, 0] high[5, 7] {
    ^bb0(%arg2: index, %arg3: index):
      tensor.yield %c5 : f32
  } : tensor<5x6xf32> to tensor<10x13xf32>
  %1 = call @make_vector() : () -> vector<7x9xf32>
  %2 = vector.mask %mask {vector.transfer_write %1, %0[%c0, %c0]
      : vector<7x9xf32>, tensor<10x13xf32> } : vector<7x9xi1> -> tensor<10x13xf32>
  %3 = tensor.extract_slice %2[0, 0] [5, 6] [1, 1] : tensor<10x13xf32> to tensor<5x6xf32>
  return %3 : tensor<5x6xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

func.func private @make_vector() -> vector<7x9xf32>

// CHECK-LABEL:   func.func @pad_and_transfer_write_static_low_dynamic_high(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<?x?xf32>,
// CHECK-SAME:      %[[SIZE:.*]]: index,
// CHECK-SAME:      %[[ARG2:.*]]: index) -> tensor<?x6xf32> {
// CHECK:           %[[C_6:.*]] = arith.constant 6 : index
// CHECK:           %[[C_0:.*]] = arith.constant 0 : index
// CHECK:           %[[EXTRACT_SLICE_0:.*]] = tensor.extract_slice %[[ARG0]][0, 0] {{\[}}%[[SIZE]], 6] [1, 1] : tensor<?x?xf32> to tensor<?x6xf32>
// CHECK:           %[[VEC:.*]] = call @make_vector() : () -> vector<7x9xf32>
// CHECK:           %[[CREATE_MASK_0:.*]] = vector.create_mask %[[SIZE]], %[[C_6]] : vector<7x9xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[CREATE_MASK_0]] { vector.transfer_write %[[VEC]], %[[EXTRACT_SLICE_0]]{{\[}}%[[C_0]], %[[C_0]]] {in_bounds = [true, true]} : vector<7x9xf32>, tensor<?x6xf32> } : vector<7x9xi1> -> tensor<?x6xf32>
// CHECK:           return %[[RES]] : tensor<?x6xf32>
func.func @pad_and_transfer_write_static_low_dynamic_high(
    %arg0: tensor<?x?xf32>, %size: index, %padding: index) -> tensor<?x6xf32> {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5.0 : f32
  %s = tensor.extract_slice %arg0[0, 0] [%size, 6] [1, 1]
      : tensor<?x?xf32> to tensor<?x6xf32>
  %0 = tensor.pad %s low[0, 0] high[%padding, 7] {
    ^bb0(%arg2: index, %arg3: index):
      tensor.yield %c5 : f32
  } : tensor<?x6xf32> to tensor<?x13xf32>
  %1 = call @make_vector() : () -> vector<7x9xf32>
  %2 = vector.transfer_write %1, %0[%c0, %c0] {in_bounds = [true, true]}
      : vector<7x9xf32>, tensor<?x13xf32>
  %3 = tensor.extract_slice %2[0, 0] [%size, 6] [1, 1] : tensor<?x13xf32> to tensor<?x6xf32>
  return %3 : tensor<?x6xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

func.func private @make_vector() -> vector<7x9xf32>

// Negative test - low pad is non-zero

// CHECK-LABEL: func @pad_and_transfer_write_static_non_zero_low_pad
//   CHECK:   tensor.pad
func.func @pad_and_transfer_write_static_non_zero_low_pad(
    %arg0: tensor<5x6xf32>) -> tensor<5x6xf32> {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5.0 : f32
  %0 = tensor.pad %arg0 low[0, 1] high[5, 6] {
    ^bb0(%arg2: index, %arg3: index):
      tensor.yield %c5 : f32
  } : tensor<5x6xf32> to tensor<10x13xf32>
  %1 = call @make_vector() : () -> vector<7x9xf32>
  %2 = vector.transfer_write %1, %0[%c0, %c0]
      : vector<7x9xf32>, tensor<10x13xf32>
  %3 = tensor.extract_slice %2[0, 0] [5, 6] [1, 1] : tensor<10x13xf32> to tensor<5x6xf32>
  return %3 : tensor<5x6xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

// Negative test - TransferWriteOp result is not _directly_ consumed by an
// ExtractSliceOp (noet the non-zero offset).

func.func private @make_vector() -> vector<7x9xf32>

// CHECK-LABEL: func @pad_and_transfer_write_static_non_zero_offset
//   CHECK:   tensor.pad
func.func @pad_and_transfer_write_static_non_zero_offset(
    %arg0: tensor<5x6xf32>) -> tensor<5x6xf32> {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5.0 : f32
  %0 = tensor.pad %arg0 low[0, 0] high[5, 7] {
    ^bb0(%arg2: index, %arg3: index):
      tensor.yield %c5 : f32
  } : tensor<5x6xf32> to tensor<10x13xf32>
  %1 = call @make_vector() : () -> vector<7x9xf32>
  %2 = vector.transfer_write %1, %0[%c0, %c0]
      : vector<7x9xf32>, tensor<10x13xf32>
  %3 = tensor.extract_slice %2[0, 1] [5, 6] [1, 1] : tensor<10x13xf32> to tensor<5x6xf32>
  return %3 : tensor<5x6xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

///----------------------------------------------------------------------------------------
/// [Pattern: PadOpVectorizationWithInsertSlicePattern]
///----------------------------------------------------------------------------------------

func.func private @make_vector() -> tensor<12x13xf32>

// CHECK-LABEL:   func.func @pad_and_insert_slice_source(
// CHECK-SAME:      %[[ARG0:.*]]: tensor<5x6xf32>) -> tensor<12x13xf32> {
// CHECK:           %[[C_0:.*]] = arith.constant 6 : index
// CHECK:           %[[C_1:.*]] = arith.constant 5 : index
// CHECK:           %[[C_2:.*]] = arith.constant 0 : index
// CHECK:           %[[C_3:.*]] = arith.constant 5.000000e+00 : f32
// CHECK:           %[[VAL_0:.*]] = call @make_vector() : () -> tensor<12x13xf32>
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[C_1]], %[[C_0]] : vector<7x9xi1>
// CHECK:           %[[MASK_0:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[ARG0]]{{\[}}%[[C_2]], %[[C_2]]], %[[C_3]] {in_bounds = [true, true]} : tensor<5x6xf32>, vector<7x9xf32> } : vector<7x9xi1> -> vector<7x9xf32>
// CHECK:           %[[WRITE:.*]] = vector.transfer_write %[[MASK_0]], %[[VAL_0]]{{\[}}%[[C_2]], %[[C_2]]] {in_bounds = [true, true]} : vector<7x9xf32>, tensor<12x13xf32>
// CHECK:           return %[[WRITE]] : tensor<12x13xf32>
func.func @pad_and_insert_slice_source(
    %arg0: tensor<5x6xf32>) -> tensor<12x13xf32> {
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5.0 : f32
  %0 = tensor.pad %arg0 low[0, 0] high[2, 3] {
    ^bb0(%arg2: index, %arg3: index):
      tensor.yield %c5 : f32
  } : tensor<5x6xf32> to tensor<7x9xf32>
  %1 = call @make_vector() : () -> tensor<12x13xf32>
  %r = tensor.insert_slice %0 into %1[0, 0][7, 9][1, 1] : tensor<7x9xf32> into tensor<12x13xf32>
  return %r : tensor<12x13xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}

// -----

func.func private @make_vector() -> tensor<12x13xf32>

// The destination of tensor.insert_slice matches the result of tensor.pad -
// not supported.

// CHECK-LABEL:   func.func @pad_and_insert_slice_dest(
// CHECK-NOT:     vector.transfer_read
// CHECK-NOT:     vector.transfer_write

func.func @pad_and_insert_slice_dest(
    %arg0: tensor<1x5x6xf32>) -> tensor<1x12x13xf32> {
  %c5 = arith.constant 5.0 : f32
  %0 = tensor.pad %arg0 low[0, 0, 0] high[0, 7, 7] {
    ^bb0(%arg2: index, %arg3: index, %arg4: index):
      tensor.yield %c5 : f32
  } : tensor<1x5x6xf32> to tensor<1x12x13xf32>
  %1 = call @make_vector() : () -> tensor<12x13xf32>
  %r = tensor.insert_slice %1 into %0[0, 0, 0][1, 12, 13][1, 1, 1] : tensor<12x13xf32> into tensor<1x12x13xf32>
  return %r : tensor<1x12x13xf32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg1: !transform.any_op {transform.readonly}) {
    %func_op = transform.structured.match ops{["func.func"]} in %arg1 : (!transform.any_op) -> !transform.op<"func.func">

    transform.apply_patterns to %func_op {
      transform.apply_patterns.linalg.pad_vectorization
    } : !transform.op<"func.func">
    transform.yield
  }
}
