// RUN: mlir-opt %s --verify-each \
// RUN:   --pass-pipeline='builtin.module(func.func(sharding-propagation,shard-partition),canonicalize)' \
// RUN:   | FileCheck %s --implicit-check-not=shard.all_reduce

shard.grid @grid(shape = 2x2)

// Propagate a result split on an independent axis back to both operands.
// CHECK-LABEL: func.func @parallel_axis_from_result(
// CHECK-SAME: %[[INPUT:[^ ]+]]: tensor<8x8xf32>, %[[INIT:[^ ]+]]: tensor<8x8xf32>
// CHECK-NOT: shard.all_gather
// CHECK: %[[RESULT:.*]] = linalg.softmax dimension(0) ins(%[[INPUT]] : tensor<8x8xf32>) outs(%[[INIT]] : tensor<8x8xf32>)
// CHECK: return %[[RESULT]] : tensor<8x8xf32>
func.func @parallel_axis_from_result(%input: tensor<8x16xf32>,
                                     %init: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %columns = shard.sharding @grid split_axes = [[], [1]] : !shard.sharding
  %result = linalg.softmax dimension(0) ins(%input : tensor<8x16xf32>)
      outs(%init : tensor<8x16xf32>) -> tensor<8x16xf32>
  %out = shard.shard %result to %columns annotate_for_users : tensor<8x16xf32>
  return %out : tensor<8x16xf32>
}

// Gather the normalization axis while retaining the independent row split.
// CHECK-LABEL: func.func @gather_normalization_axis(
// CHECK-SAME: %[[SHARD:[^ ]+]]: tensor<4x8xf32>, %[[INIT:[^ ]+]]: tensor<4x16xf32>
// CHECK: %[[GATHER:.*]] = shard.all_gather %[[SHARD]] on @grid grid_axes = [1] gather_axis = 1 : tensor<4x8xf32> -> tensor<4x16xf32>
// CHECK: %[[RESULT:.*]] = linalg.softmax dimension(1) ins(%[[GATHER]] : tensor<4x16xf32>) outs(%[[INIT]] : tensor<4x16xf32>)
// CHECK: return %[[RESULT]] : tensor<4x16xf32>
func.func @gather_normalization_axis(%input: tensor<8x16xf32>,
                                      %init: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %input_layout = shard.sharding @grid split_axes = [[0], [1]] : !shard.sharding
  %rows = shard.sharding @grid split_axes = [[0]] : !shard.sharding
  %sharded_input = shard.shard %input to %input_layout : tensor<8x16xf32>
  %result = linalg.softmax dimension(1) ins(%sharded_input : tensor<8x16xf32>)
      outs(%init : tensor<8x16xf32>) -> tensor<8x16xf32>
  %out = shard.shard %result to %rows annotate_for_users : tensor<8x16xf32>
  return %out : tensor<8x16xf32>
}

// With no independent dimension, gather before Softmax and reshard its
// result if the consumer requests a split.
// CHECK-LABEL: func.func @only_normalization_axis(
// CHECK: %[[GATHER:.*]] = shard.all_gather %{{.*}} on @grid grid_axes = [0] gather_axis = 0 : tensor<8xf32> -> tensor<16xf32>
// CHECK: %[[RESULT:.*]] = linalg.softmax dimension(0) ins(%[[GATHER]] : tensor<16xf32>) outs(%{{.*}} : tensor<16xf32>)
// CHECK: %[[OUT:.*]] = shard.all_slice %[[RESULT]] on @grid grid_axes = [0] slice_axis = 0 : tensor<16xf32> -> tensor<8xf32>
// CHECK: return %[[OUT]] : tensor<8xf32>
func.func @only_normalization_axis(%input: tensor<16xf32>,
                                    %init: tensor<16xf32>) -> tensor<16xf32> {
  %split = shard.sharding @grid split_axes = [[0]] : !shard.sharding
  %replicated = shard.sharding @grid split_axes = [[]] : !shard.sharding
  %sharded_input = shard.shard %input to %split : tensor<16xf32>
  %replicated_init = shard.shard %init to %replicated annotate_for_users : tensor<16xf32>
  %result = linalg.softmax dimension(0) ins(%sharded_input : tensor<16xf32>)
      outs(%replicated_init : tensor<16xf32>) -> tensor<16xf32>
  %out = shard.shard %result to %split annotate_for_users : tensor<16xf32>
  return %out : tensor<16xf32>
}

shard.grid @line(shape = 2)

// Release the grid axis from the column split before using it to split rows.
// CHECK-LABEL: func.func @columns_to_rows(
// CHECK-SAME: %[[COLS:[^ ]+]]: tensor<2x1xf32>, %[[INIT:[^ ]+]]: tensor<1x2xf32>
// CHECK-NEXT: %[[ROWS_FULL:.*]] = shard.all_gather %[[COLS]] on @line grid_axes = [0] gather_axis = 1 : tensor<2x1xf32> -> tensor<2x2xf32>
// CHECK-NEXT: %[[ROW:.*]] = shard.all_slice %[[ROWS_FULL]] on @line grid_axes = [0] slice_axis = 0 : tensor<2x2xf32> -> tensor<1x2xf32>
// CHECK-NEXT: %[[RESULT:.*]] = linalg.softmax dimension(1) ins(%[[ROW]] : tensor<1x2xf32>) outs(%[[INIT]] : tensor<1x2xf32>)
// CHECK-NEXT: return %[[RESULT]] : tensor<1x2xf32>
func.func @columns_to_rows(%input: tensor<2x2xf32>,
                           %init: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %columns = shard.sharding @line split_axes = [[], [0]] : !shard.sharding
  %rows = shard.sharding @line split_axes = [[0]] : !shard.sharding
  %sharded_input = shard.shard %input to %columns : tensor<2x2xf32>
  %result = linalg.softmax dimension(1) ins(%sharded_input : tensor<2x2xf32>)
      outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
  %out = shard.shard %result to %rows annotate_for_users : tensor<2x2xf32>
  return %out : tensor<2x2xf32>
}

// Matching uneven row splits can feed Softmax directly.
// CHECK-LABEL: func.func @uneven_rows(
// CHECK-SAME: %[[INPUT:[^ ]+]]: tensor<?x16xf32>, %[[INIT:[^ ]+]]: tensor<?x16xf32>
// CHECK-NEXT: %[[RESULT:.*]] = linalg.softmax dimension(1) ins(%[[INPUT]] : tensor<?x16xf32>) outs(%[[INIT]] : tensor<?x16xf32>)
// CHECK-NEXT: return %[[RESULT]] : tensor<?x16xf32>
func.func @uneven_rows(%input: tensor<8x16xf32>,
                       %init: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %rows = shard.sharding @line split_axes = [[0]]
      sharded_dims_offsets = [0, 3, 8] : !shard.sharding
  %sharded_input = shard.shard %input to %rows annotate_for_users : tensor<8x16xf32>
  %sharded_init = shard.shard %init to %rows annotate_for_users : tensor<8x16xf32>
  %result = linalg.softmax dimension(1) ins(%sharded_input : tensor<8x16xf32>)
      outs(%sharded_init : tensor<8x16xf32>) -> tensor<8x16xf32>
  %sharded_result = shard.shard %result to %rows : tensor<8x16xf32>
  %out = shard.shard %sharded_result to %rows annotate_for_users : tensor<8x16xf32>
  return %out : tensor<8x16xf32>
}

// Reshard the complete Softmax result in the requested grid-axis order.
// CHECK-LABEL: func.func @two_axes(
// CHECK-SAME: %[[INPUT:[^ ]+]]: tensor<4xf32>, %[[INIT:[^ ]+]]: tensor<16xf32>
// CHECK-NEXT: %[[GATHER:.*]] = shard.all_gather %[[INPUT]] on @grid grid_axes = [1, 0] gather_axis = 0 : tensor<4xf32> -> tensor<16xf32>
// CHECK-NEXT: %[[RESULT:.*]] = linalg.softmax dimension(0) ins(%[[GATHER]] : tensor<16xf32>) outs(%[[INIT]] : tensor<16xf32>)
// CHECK-NEXT: %[[OUT:.*]] = shard.all_slice %[[RESULT]] on @grid grid_axes = [1, 0] slice_axis = 0 : tensor<16xf32> -> tensor<4xf32>
// CHECK-NEXT: return %[[OUT]] : tensor<4xf32>
func.func @two_axes(%input: tensor<16xf32>,
                    %init: tensor<16xf32>) -> tensor<16xf32> {
  %split = shard.sharding @grid split_axes = [[1, 0]] : !shard.sharding
  %replicated = shard.sharding @grid split_axes = [[]] : !shard.sharding
  %sharded_input = shard.shard %input to %split : tensor<16xf32>
  %replicated_init = shard.shard %init to %replicated annotate_for_users : tensor<16xf32>
  %result = linalg.softmax dimension(0) ins(%sharded_input : tensor<16xf32>)
      outs(%replicated_init : tensor<16xf32>) -> tensor<16xf32>
  %out = shard.shard %result to %split annotate_for_users : tensor<16xf32>
  return %out : tensor<16xf32>
}
