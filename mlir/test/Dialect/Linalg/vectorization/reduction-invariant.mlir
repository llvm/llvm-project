// RUN: mlir-opt %s -transform-interpreter -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @invariant_reduction
// CHECK: %[[V:.*]] = vector.broadcast %{{.*}} : f32 to vector<2xf32>
// CHECK: vector.multi_reduction <add>, %[[V]], %{{.*}} [0] : vector<2xf32> to f32
func.func @invariant_reduction(%input: tensor<2xf32>, %init: tensor<f32>, %value: f32) -> tensor<f32> {
  %result = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>],
    iterator_types = ["reduction"]
  } ins(%input : tensor<2xf32>) outs(%init : tensor<f32>) {
  ^bb0(%unused: f32, %acc: f32):
    %sum = arith.addf %acc, %value : f32
    linalg.yield %sum : f32
  } -> tensor<f32>
  return %result : tensor<f32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %op vector_sizes [2] : !transform.any_op
    transform.yield
  }
}

// -----

// CHECK-LABEL: func.func @masked_invariant_reduction
// CHECK: %[[V:.*]] = vector.broadcast %{{.*}} : f32 to vector<4xf32>
// CHECK: vector.mask %{{.*}} { vector.multi_reduction <add>, %[[V]], %{{.*}} [0] : vector<4xf32> to f32 }
func.func @masked_invariant_reduction(%input: tensor<?xf32>, %init: tensor<f32>, %value: f32) -> tensor<f32> {
  %result = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>],
    iterator_types = ["reduction"]
  } ins(%input : tensor<?xf32>) outs(%init : tensor<f32>) {
  ^bb0(%unused: f32, %acc: f32):
    %sum = arith.addf %acc, %value : f32
    linalg.yield %sum : f32
  } -> tensor<f32>
  return %result : tensor<f32>
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %op = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %op vector_sizes [4] : !transform.any_op
    transform.yield
  }
}
