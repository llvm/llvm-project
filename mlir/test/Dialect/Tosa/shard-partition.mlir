// RUN: mlir-opt \
// RUN:   --pass-pipeline="builtin.module(func.func(shard-partition))" \
// RUN:   %s | FileCheck %s

shard.grid @grid_1d(shape = 2)

// CHECK-LABEL: func @matmul_batch_split
func.func @matmul_batch_split(
  // CHECK-SAME: %[[A:.*]]: tensor<1x4x8xf32>, %[[B:.*]]: tensor<1x8x4xf32>, %[[ZP:.*]]: tensor<1xf32>) -> tensor<1x4x4xf32> {
  %a: tensor<2x4x8xf32>, %b: tensor<2x8x4xf32>, %zp: tensor<1xf32>
) -> tensor<2x4x4xf32> {
  %s = shard.sharding @grid_1d split_axes = [[0]] : !shard.sharding
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %s annotate_for_users : tensor<2x4x8xf32>
  %b_s = shard.shard %b to %s annotate_for_users : tensor<2x8x4xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // CHECK-NEXT: %[[RES:.*]] = tosa.matmul %[[A]], %[[B]], %[[ZP]], %[[ZP]] : (tensor<1x4x8xf32>, tensor<1x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x4x4xf32>
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<2x4x8xf32>, tensor<2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4xf32>
  %1 = shard.shard %0 to %s : tensor<2x4x4xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<2x4x4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x4x4xf32>
  return %2 : tensor<2x4x4xf32>
}

// CHECK-LABEL: func @matmul_k_split
func.func @matmul_k_split(
  // CHECK-SAME: %[[A:.*]]: tensor<2x4x4xf32>, %[[B:.*]]: tensor<2x4x4xf32>, %[[ZP:.*]]: tensor<1xf32>) -> tensor<2x4x4xf32> {
  %a: tensor<2x4x8xf32>, %b: tensor<2x8x4xf32>, %zp: tensor<1xf32>
) -> tensor<2x4x4xf32> {
  %sa = shard.sharding @grid_1d split_axes = [[], [], [0]] : !shard.sharding
  %sb = shard.sharding @grid_1d split_axes = [[], [0]] : !shard.sharding
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %sa annotate_for_users : tensor<2x4x8xf32>
  %b_s = shard.shard %b to %sb annotate_for_users : tensor<2x8x4xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // CHECK-NEXT: %[[PARTIAL:.*]] = tosa.matmul %[[A]], %[[B]], %[[ZP]], %[[ZP]] : (tensor<2x4x4xf32>, tensor<2x4x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4xf32>
  // CHECK-NEXT: %[[RES:.*]] = shard.all_reduce %[[PARTIAL]] on @grid_1d grid_axes = [0] : tensor<2x4x4xf32> -> tensor<2x4x4xf32>
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<2x4x8xf32>, tensor<2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4xf32>
  %1 = shard.shard %0 to %r : tensor<2x4x4xf32>
  %2 = shard.shard %1 to %r annotate_for_users : tensor<2x4x4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x4x4xf32>
  return %2 : tensor<2x4x4xf32>
}

shard.grid @grid_2d(shape = 2x4)

// CHECK-LABEL: func @matmul_m_and_n_split
func.func @matmul_m_and_n_split(
  // CHECK-SAME: %[[A:.*]]: tensor<1x2x8xf32>, %[[B:.*]]: tensor<1x8x2xf32>, %[[ZP:.*]]: tensor<1xf32>) -> tensor<1x2x2xf32> {
  %a: tensor<1x4x8xf32>, %b: tensor<1x8x8xf32>, %zp: tensor<1xf32>
) -> tensor<1x4x8xf32> {
  %sa = shard.sharding @grid_2d split_axes = [[], [0]] : !shard.sharding
  %sb = shard.sharding @grid_2d split_axes = [[], [], [1]] : !shard.sharding
  %sc = shard.sharding @grid_2d split_axes = [[], [0], [1]] : !shard.sharding
  %r = shard.sharding @grid_2d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %sa annotate_for_users : tensor<1x4x8xf32>
  %b_s = shard.shard %b to %sb annotate_for_users : tensor<1x8x8xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // CHECK-NEXT: %[[RES:.*]] = tosa.matmul %[[A]], %[[B]], %[[ZP]], %[[ZP]] : (tensor<1x2x8xf32>, tensor<1x8x2xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x2x2xf32>
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<1x4x8xf32>, tensor<1x8x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x4x8xf32>
  %1 = shard.shard %0 to %sc : tensor<1x4x8xf32>
  %2 = shard.shard %1 to %sc annotate_for_users : tensor<1x4x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x2x2xf32>
  return %2 : tensor<1x4x8xf32>
}

// CHECK-LABEL: func @matmul_batch_and_k_split_i8
func.func @matmul_batch_and_k_split_i8(
  // CHECK-SAME: %[[A:.*]]: tensor<1x4x2xi8>, %[[B:.*]]: tensor<1x2x4xi8>, %[[AZP:.*]]: tensor<1xi8>, %[[BZP:.*]]: tensor<1xi8>) -> tensor<1x4x4xi32> {
  %a: tensor<2x4x8xi8>, %b: tensor<2x8x4xi8>, %azp: tensor<1xi8>, %bzp: tensor<1xi8>
) -> tensor<2x4x4xi32> {
  %sa = shard.sharding @grid_2d split_axes = [[0], [], [1]] : !shard.sharding
  %sb = shard.sharding @grid_2d split_axes = [[0], [1]] : !shard.sharding
  %sc = shard.sharding @grid_2d split_axes = [[0]] : !shard.sharding
  %r = shard.sharding @grid_2d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %sa annotate_for_users : tensor<2x4x8xi8>
  %b_s = shard.shard %b to %sb annotate_for_users : tensor<2x8x4xi8>
  %azp_s = shard.shard %azp to %r annotate_for_users : tensor<1xi8>
  %bzp_s = shard.shard %bzp to %r annotate_for_users : tensor<1xi8>
  // CHECK-NEXT: %[[PARTIAL:.*]] = tosa.matmul %[[A]], %[[B]], %[[AZP]], %[[BZP]] : (tensor<1x4x2xi8>, tensor<1x2x4xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x4x4xi32>
  // CHECK-NEXT: %[[RES:.*]] = shard.all_reduce %[[PARTIAL]] on @grid_2d grid_axes = [1] : tensor<1x4x4xi32> -> tensor<1x4x4xi32>
  %0 = tosa.matmul %a_s, %b_s, %azp_s, %bzp_s : (tensor<2x4x8xi8>, tensor<2x8x4xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<2x4x4xi32>
  %1 = shard.shard %0 to %sc : tensor<2x4x4xi32>
  %2 = shard.shard %1 to %sc annotate_for_users : tensor<2x4x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x4x4xi32>
  return %2 : tensor<2x4x4xi32>
}

// CHECK-LABEL: func @matmul_rank_4_replicated
func.func @matmul_rank_4_replicated(
  // CHECK-SAME: %[[A:.*]]: tensor<2x2x4x8xf32>, %[[B:.*]]: tensor<2x2x8x4xf32>, %[[ZP:.*]]: tensor<1xf32>) -> tensor<2x2x4x4xf32> {
  %a: tensor<2x2x4x8xf32>, %b: tensor<2x2x8x4xf32>, %zp: tensor<1xf32>
) -> tensor<2x2x4x4xf32> {
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %r annotate_for_users : tensor<2x2x4x8xf32>
  %b_s = shard.shard %b to %r annotate_for_users : tensor<2x2x8x4xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // CHECK-NEXT: %[[RES:.*]] = tosa.matmul %[[A]], %[[B]], %[[ZP]], %[[ZP]] : (tensor<2x2x4x8xf32>, tensor<2x2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x2x4x4xf32>
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<2x2x4x8xf32>, tensor<2x2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x2x4x4xf32>
  %1 = shard.shard %0 to %r : tensor<2x2x4x4xf32>
  %2 = shard.shard %1 to %r annotate_for_users : tensor<2x2x4x4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2x4x4xf32>
  return %2 : tensor<2x2x4x4xf32>
}

// CHECK-LABEL: func @matmul_missing_batch_split
func.func @matmul_missing_batch_split(
  // CHECK-SAME: %[[A:.*]]: tensor<4x4x8xf32>, %[[B:.*]]: tensor<1x4x8x16xf32>, %[[ZP:.*]]: tensor<1xf32>) -> tensor<1x4x4x16xf32> {
  %a: tensor<4x4x8xf32>, %b: tensor<2x4x8x16xf32>, %zp: tensor<1xf32>
) -> tensor<2x4x4x16xf32> {
  %s = shard.sharding @grid_1d split_axes = [[0]] : !shard.sharding
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %r annotate_for_users : tensor<4x4x8xf32>
  %b_s = shard.shard %b to %s annotate_for_users : tensor<2x4x8x16xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // CHECK-NEXT: %[[RES:.*]] = tosa.matmul %[[A]], %[[B]], %[[ZP]], %[[ZP]] : (tensor<4x4x8xf32>, tensor<1x4x8x16xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x4x4x16xf32>
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<4x4x8xf32>, tensor<2x4x8x16xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4x16xf32>
  %1 = shard.shard %0 to %s : tensor<2x4x4x16xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<2x4x4x16xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x4x4x16xf32>
  return %2 : tensor<2x4x4x16xf32>
}

// CHECK-LABEL: func @matmul_broadcast_batch_split
func.func @matmul_broadcast_batch_split(
  // CHECK-SAME: %[[A:.*]]: tensor<1x4x8xf32>, %[[B:.*]]: tensor<1x8x4xf32>, %[[ZP:.*]]: tensor<1xf32>) -> tensor<1x4x4xf32> {
  %a: tensor<1x4x8xf32>, %b: tensor<2x8x4xf32>, %zp: tensor<1xf32>
) -> tensor<2x4x4xf32> {
  %s = shard.sharding @grid_1d split_axes = [[0]] : !shard.sharding
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %r annotate_for_users : tensor<1x4x8xf32>
  %b_s = shard.shard %b to %s annotate_for_users : tensor<2x8x4xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // CHECK-NEXT: %[[RES:.*]] = tosa.matmul %[[A]], %[[B]], %[[ZP]], %[[ZP]] : (tensor<1x4x8xf32>, tensor<1x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x4x4xf32>
  %0 = tosa.matmul %a_s, %b_s, %zp_s, %zp_s : (tensor<1x4x8xf32>, tensor<2x8x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x4xf32>
  %1 = shard.shard %0 to %s : tensor<2x4x4xf32>
  %2 = shard.shard %1 to %s annotate_for_users : tensor<2x4x4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x4x4xf32>
  return %2 : tensor<2x4x4xf32>
}

// CHECK-LABEL: func @matmul_t_k_split
func.func @matmul_t_k_split(
  // CHECK-SAME: %[[A:.*]]: tensor<2x4x4xf32>, %[[B:.*]]: tensor<2x16x4xf32>, %[[ZP:.*]]: tensor<1xf32>) -> tensor<2x4x16xf32> {
  %a: tensor<2x4x8xf32>, %b: tensor<2x16x8xf32>, %zp: tensor<1xf32>
) -> tensor<2x4x16xf32> {
  %s = shard.sharding @grid_1d split_axes = [[], [], [0]] : !shard.sharding
  %r = shard.sharding @grid_1d split_axes = [[]] : !shard.sharding
  %a_s = shard.shard %a to %s annotate_for_users : tensor<2x4x8xf32>
  %b_s = shard.shard %b to %s annotate_for_users : tensor<2x16x8xf32>
  %zp_s = shard.shard %zp to %r annotate_for_users : tensor<1xf32>
  // CHECK-NEXT: %[[PARTIAL:.*]] = tosa.matmul_t %[[A]], %[[B]], %[[ZP]], %[[ZP]] : (tensor<2x4x4xf32>, tensor<2x16x4xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x16xf32>
  // CHECK-NEXT: %[[RES:.*]] = shard.all_reduce %[[PARTIAL]] on @grid_1d grid_axes = [0] : tensor<2x4x16xf32> -> tensor<2x4x16xf32>
  %0 = tosa.matmul_t %a_s, %b_s, %zp_s, %zp_s : (tensor<2x4x8xf32>, tensor<2x16x8xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<2x4x16xf32>
  %1 = shard.shard %0 to %r : tensor<2x4x16xf32>
  %2 = shard.shard %1 to %r annotate_for_users : tensor<2x4x16xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x4x16xf32>
  return %2 : tensor<2x4x16xf32>
}
