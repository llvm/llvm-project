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
  // expected-error @+1 {{'tosa.matmul' op operands and result must be split over the same grid axes along each dimension of the matmul}}
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<2x4x8xf32>, tensor<2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4xf32>
  %1 = shard.shard %0 to %r : tensor<2x4x4xf32>
  %2 = shard.shard %1 to %r annotate_for_users : tensor<2x4x4xf32>
  return %2 : tensor<2x4x4xf32>
}

// -----

shard.grid @grid_1d(shape = 2)

func.func @matmul_result_split_mismatch(
  %a: tensor<2x4x8xf32>, %b: tensor<2x8x4xf32>, %zp: tensor<1xf32>
) -> tensor<2x4x4xf32> {
  %sc = shard.sharding @grid_1d split_axes = [[], [0]] : !shard.sharding
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %r annotate_for_users : tensor<2x4x8xf32>
  %b_s = shard.shard %b to %r annotate_for_users : tensor<2x8x4xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // expected-error @+1 {{'tosa.matmul' op operands and result must be split over the same grid axes along each dimension of the matmul}}
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<2x4x8xf32>, tensor<2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4xf32>
  %1 = shard.shard %0 to %sc : tensor<2x4x4xf32>
  %2 = shard.shard %1 to %sc annotate_for_users : tensor<2x4x4xf32>
  return %2 : tensor<2x4x4xf32>
}

