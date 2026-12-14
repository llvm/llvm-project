// RUN: mlir-opt \
// RUN:   --pass-pipeline="builtin.module(func.func(shard-partition))" \
// RUN:   %s -split-input-file -verify-diagnostics

shard.grid @grid_1d(shape = 2)

func.func @matmul_k_split_mismatch(
  %a: tensor<2x4x8xf32>, %b: tensor<2x8x4xf32>, %zp: tensor<1xf32>
) -> tensor<2x4x4xf32> {
  %sa = shard.sharding @grid_1d split_axes = [[], [], [0]] : !shard.sharding
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %sa annotate_for_users : tensor<2x4x8xf32>
  %b_s = shard.shard %b to %r annotate_for_users : tensor<2x8x4xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // expected-error @+1 {{'tosa.matmul' op operands must be split over the same grid axes along the batch and K dimensions}}
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<2x4x8xf32>, tensor<2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4xf32>
  %1 = shard.shard %0 to %r : tensor<2x4x4xf32>
  %2 = shard.shard %1 to %r annotate_for_users : tensor<2x4x4xf32>
  return %2 : tensor<2x4x4xf32>
}

// -----

shard.grid @grid_1d(shape = 2)

func.func @matmul_rank_4_split(
  %a: tensor<2x2x4x8xf32>, %b: tensor<2x2x8x4xf32>, %zp: tensor<1xf32>
) -> tensor<2x2x4x4xf32> {
  %s = shard.sharding @grid_1d split_axes = [[0]] : !shard.sharding
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %s annotate_for_users : tensor<2x2x4x8xf32>
  %b_s = shard.shard %b to %s annotate_for_users : tensor<2x2x8x4xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // expected-error @+1 {{'tosa.matmul' op can only be partitioned with rank-3 operands of the same batch size, unless it is fully replicated}}
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<2x2x4x8xf32>, tensor<2x2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x2x4x4xf32>
  %1 = shard.shard %0 to %s : tensor<2x2x4x4xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<2x2x4x4xf32>
  return %2 : tensor<2x2x4x4xf32>
}

// -----

shard.grid @grid_1d(shape = 2)

func.func @matmul_broadcast_batch_split(
  %a: tensor<1x4x8xf32>, %b: tensor<2x8x4xf32>, %zp: tensor<1xf32>
) -> tensor<2x4x4xf32> {
  %sa = shard.sharding @grid_1d split_axes = [[], [0]] : !shard.sharding
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %sa annotate_for_users : tensor<1x4x8xf32>
  %b_s = shard.shard %b to %r annotate_for_users : tensor<2x8x4xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // expected-error @+1 {{'tosa.matmul' op can only be partitioned with rank-3 operands of the same batch size, unless it is fully replicated}}
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<1x4x8xf32>, tensor<2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4xf32>
  %1 = shard.shard %0 to %sa : tensor<2x4x4xf32>
  %2 = shard.shard %1 to %sa annotate_for_users : tensor<2x4x4xf32>
  return %2 : tensor<2x4x4xf32>
}
