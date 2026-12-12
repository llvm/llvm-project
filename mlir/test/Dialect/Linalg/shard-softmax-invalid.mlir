// RUN: not mlir-opt %s --pass-pipeline='builtin.module(func.func(shard-partition))' 2>&1 | FileCheck %s

shard.grid @grid(shape = 2)

// Direct partitioning cannot clone a local softmax of partial rows.
func.func @split_normalization_axis(%input: tensor<8x16xf32>,
                                     %init: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %columns = shard.sharding @grid split_axes = [[], [0]] : !shard.sharding
  %sharded_input = shard.shard %input to %columns annotate_for_users : tensor<8x16xf32>
  %sharded_init = shard.shard %init to %columns annotate_for_users : tensor<8x16xf32>
  // CHECK: error: 'linalg.softmax' op requires the normalization dimension to be unsharded
  %result = linalg.softmax dimension(1) ins(%sharded_input : tensor<8x16xf32>)
      outs(%sharded_init : tensor<8x16xf32>) -> tensor<8x16xf32>
  %sharded_result = shard.shard %result to %columns : tensor<8x16xf32>
  %out = shard.shard %sharded_result to %columns annotate_for_users : tensor<8x16xf32>
  return %out : tensor<8x16xf32>
}
