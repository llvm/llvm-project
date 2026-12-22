// RUN: mlir-opt %s --pass-pipeline='builtin.module(func.func(shard-partition),canonicalize)' | FileCheck %s

shard.grid @grid(shape = 2)

// CHECK-LABEL: func.func @columns_to_rows(
// CHECK-SAME: %[[INPUT:[^ ]+]]: tensor<2x1xf32>) -> tensor<1x2xf32>
// CHECK: %[[GATHER:.*]] = shard.all_gather %[[INPUT]] on @grid grid_axes = [0] gather_axis = 1
// CHECK-SAME: : tensor<2x1xf32> -> tensor<2x2xf32>
// CHECK: %[[SLICE:.*]] = shard.all_slice %[[GATHER]] on @grid grid_axes = [0] slice_axis = 0
// CHECK-SAME: : tensor<2x2xf32> -> tensor<1x2xf32>
// CHECK: return %[[SLICE]] : tensor<1x2xf32>
func.func @columns_to_rows(%input: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %columns = shard.sharding @grid split_axes = [[], [0]] : !shard.sharding
  %rows = shard.sharding @grid split_axes = [[0]] : !shard.sharding
  %column_shards = shard.shard %input to %columns : tensor<2x2xf32>
  %row_shards = shard.shard %column_shards to %rows annotate_for_users : tensor<2x2xf32>
  return %row_shards : tensor<2x2xf32>
}
