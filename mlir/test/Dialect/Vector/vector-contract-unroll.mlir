// RUN: mlir-opt %s -transform-preload-library='transform-library-paths=%p/td/unroll-contract.mlir' \
// RUN: -transform-interpreter=entry-point=unroll_contract --split-input-file | FileCheck %s
// RUN: mlir-opt %s -test-vector-unrolling-patterns -split-input-file | FileCheck %s --check-prefix=SCALAR

// TODO: Merge with vector-unroll-contract.mlir

//===----------------------------------------------------------------------===//
// Test  UnrollContractionPattern
//
// Target shape: [1, 8, 4]
//===----------------------------------------------------------------------===//
// CHECK-LABEL: @matmul
func.func @matmul(%lhs: vector<8x4xf32>, %rhs: vector<4x8xf32>, %acc: vector<8x8xf32>) -> vector<8x8xf32> {

// CHECK-COUNT-8: vector.contract  {{.*}} : vector<1x4xf32>, vector<4x8xf32> into vector<1x8xf32>
  %res = vector.contract {
    indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : vector<8x4xf32>, vector<4x8xf32> into vector<8x8xf32>

  return %res : vector<8x8xf32>
}

// -----

// Similar as above, but the RHS is scalable (N dim)

// CHECK-LABEL: @matmul_scalable_rhs
func.func @matmul_scalable_rhs(%lhs: vector<8x4xf32>, %rhs: vector<4x[8]xf32>, %acc: vector<8x[8]xf32>) -> vector<8x[8]xf32> {

// CHECK-COUNT-8: vector.contract  {{.*}} : vector<1x4xf32>, vector<4x[8]xf32> into vector<1x[8]xf32>
  %res = vector.contract {
    indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : vector<8x4xf32>, vector<4x[8]xf32> into vector<8x[8]xf32>

  return %res : vector<8x[8]xf32>
}

// -----

// The RHS of a batched matvec has one fewer dimension than the LHS.
// CHECK-LABEL: @batch_matvec
// CHECK-SAME:  %[[LHS:.*]]: vector<2x8x4xf32>, %[[RHS:.*]]: vector<2x4xf32>, %[[ACC:.*]]: vector<2x8xf32>
// CHECK-DAG:   %[[LHS0:.*]] = vector.extract_strided_slice %[[LHS]] offsets = [0, 0, 0], sizes = [1, 8, 4], strides = [1, 1, 1]
// CHECK-DAG:   %[[RHS0:.*]] = vector.extract_strided_slice %[[RHS]] offsets = [0, 0], sizes = [1, 4], strides = [1, 1]
// CHECK-DAG:   %[[ACC0:.*]] = vector.extract_strided_slice %[[ACC]] offsets = [0, 0], sizes = [1, 8], strides = [1, 1]
// CHECK:       vector.contract {{.*}} %[[LHS0]], %[[RHS0]], %[[ACC0]] : vector<1x8x4xf32>, vector<1x4xf32> into vector<1x8xf32>
// CHECK-DAG:   %[[LHS1:.*]] = vector.extract_strided_slice %[[LHS]] offsets = [1, 0, 0], sizes = [1, 8, 4], strides = [1, 1, 1]
// CHECK-DAG:   %[[RHS1:.*]] = vector.extract_strided_slice %[[RHS]] offsets = [1, 0], sizes = [1, 4], strides = [1, 1]
// CHECK-DAG:   %[[ACC1:.*]] = vector.extract_strided_slice %[[ACC]] offsets = [1, 0], sizes = [1, 8], strides = [1, 1]
// CHECK:       vector.contract {{.*}} %[[LHS1]], %[[RHS1]], %[[ACC1]] : vector<1x8x4xf32>, vector<1x4xf32> into vector<1x8xf32>
func.func @batch_matvec(%lhs: vector<2x8x4xf32>, %rhs: vector<2x4xf32>, %acc: vector<2x8xf32>) -> vector<2x8xf32> {
  %res = vector.contract {
    indexing_maps = [affine_map<(b, m, k) -> (b, m, k)>, affine_map<(b, m, k) -> (b, k)>, affine_map<(b, m, k) -> (b, m)>],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : vector<2x8x4xf32>, vector<2x4xf32> into vector<2x8xf32>
  return %res : vector<2x8xf32>
}

// -----

// The target shape for the scalable N dim (8) is different from the source dim
// (16) - unrolling scalable dims is not supported.

// CHECK-LABEL: @negative_matmul_scalable_rhs
func.func @negative_matmul_scalable_rhs(%lhs: vector<8x4xf32>, %rhs: vector<4x[16]xf32>, %acc: vector<8x[16]xf32>) -> vector<8x[16]xf32> {

// CHECK-COUNT-1: vector.contract  {{.*}} : vector<8x4xf32>, vector<4x[16]xf32> into vector<8x[16]xf32>
  %res = vector.contract {
    indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : vector<8x4xf32>, vector<4x[16]xf32> into vector<8x[16]xf32>

  return %res : vector<8x[16]xf32>
}

// -----

// Similar as above, but the LHS is scalable (M dim). The M and N dim were adjusted to enable unrolling.

// CHECK-LABEL: @matmul_scalable_lhs
func.func @matmul_scalable_lhs(%lhs: vector<[1]x4xf32>, %rhs: vector<4x16xf32>, %acc: vector<[1]x16xf32>) -> vector<[1]x16xf32> {

// CHECK-COUNT-2: vector.contract  {{.*}} : vector<[1]x4xf32>, vector<4x8xf32> into vector<[1]x8xf32>
  %res = vector.contract {
    indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : vector<[1]x4xf32>, vector<4x16xf32> into vector<[1]x16xf32>

  return %res : vector<[1]x16xf32>
}

// -----

// The target shape for the scalable M dim (1) is different from the source dim
// (8) - unrolling scalable dims is not supported.

// CHECK-LABEL: @negative_matmul_scalable_lhs
func.func @negative_matmul_scalable_lhs(%lhs: vector<[8]x4xf32>, %rhs: vector<4x8xf32>, %acc: vector<[8]x8xf32>) -> vector<[8]x8xf32> {

// CHECK-COUNT-1: vector.contract  {{.*}} : vector<[8]x4xf32>, vector<4x8xf32> into vector<[8]x8xf32>
  %res = vector.contract {
    indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>],
    iterator_types = ["parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : vector<[8]x4xf32>, vector<4x8xf32> into vector<[8]x8xf32>

  return %res : vector<[8]x8xf32>
}

// -----

// CHECK-LABEL: @negative_batched_matmul
func.func @negative_batched_matmul(%lhs: vector<1x8x4xf32>, %rhs: vector<1x4x8xf32>, %acc: vector<1x8x8xf32>) -> vector<1x8x8xf32> {

// CHECK: vector.contract  {{.*}} : vector<1x8x4xf32>, vector<1x4x8xf32> into vector<1x8x8xf32>
  %res = vector.contract {
    indexing_maps = [affine_map<(b, m, n, k) -> (b, m, k)>, affine_map<(b, m, n, k) -> (b, k, n)>, affine_map<(b, m, n, k) -> (b, m, n)>],
    iterator_types = ["parallel", "parallel", "parallel", "reduction"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : vector<1x8x4xf32>, vector<1x4x8xf32> into vector<1x8x8xf32>

  return %res : vector<1x8x8xf32>
}


// -----

// CHECK-LABEL: @negative_matmul_transpose_a
func.func @negative_matmul_transpose_a(%lhs: vector<4x8xf32>, %rhs: vector<4x8xf32>, %acc: vector<8x8xf32>) -> vector<8x8xf32> {

// CHECK: vector.contract  {{.*}} : vector<4x8xf32>, vector<4x8xf32> into vector<8x8xf32>
  %res = vector.contract {
    indexing_maps = [affine_map<(k, m, n) -> (k, m)>, affine_map<(k, m, n) -> (k, n)>, affine_map<(k, m, n) -> (m, n)>],
    iterator_types = ["reduction", "parallel", "parallel"],
    kind = #vector.kind<add>}
    %lhs, %rhs, %acc : vector<4x8xf32>, vector<4x8xf32> into vector<8x8xf32>

  return %res : vector<8x8xf32>
}

// -----

#map = affine_map<(d0) -> (d0)>
#acc = affine_map<(d0) -> ()>

func.func @vector_contract_to_scalar_f32_from_1d(%a: vector<4xf32>, %b: vector<4xf32>, %acc: f32) -> f32 {
  %r = vector.contract {indexing_maps = [#map, #map, #acc], iterator_types = ["reduction"], kind = #vector.kind<add>} %a, %b, %acc : vector<4xf32>, vector<4xf32> into f32
  return %r : f32
}

// SCALAR-LABEL: func @vector_contract_to_scalar_f32_from_1d(
// SCALAR-SAME:    %[[A:.*]]: vector<4xf32>, %[[B:.*]]: vector<4xf32>, %[[ACC:.*]]: f32) -> f32 {
// SCALAR:         %[[A0:.*]] = vector.extract_strided_slice %[[A]] offsets = [0], sizes = [2], strides = [1] : vector<4xf32> to vector<2xf32>
// SCALAR:         %[[B0:.*]] = vector.extract_strided_slice %[[B]] offsets = [0], sizes = [2], strides = [1] : vector<4xf32> to vector<2xf32>
// SCALAR:         %[[R0:.*]] = vector.contract {{.*}} %[[A0]], %[[B0]], %[[ACC]] : vector<2xf32>, vector<2xf32> into f32
// SCALAR:         %[[A1:.*]] = vector.extract_strided_slice %[[A]] offsets = [2], sizes = [2], strides = [1] : vector<4xf32> to vector<2xf32>
// SCALAR:         %[[B1:.*]] = vector.extract_strided_slice %[[B]] offsets = [2], sizes = [2], strides = [1] : vector<4xf32> to vector<2xf32>
// SCALAR:         %[[R1:.*]] = vector.contract {{.*}} %[[A1]], %[[B1]], %[[R0]] : vector<2xf32>, vector<2xf32> into f32
// SCALAR:         return %[[R1]] : f32

// -----

#map = affine_map<(d0) -> (d0)>
#acc = affine_map<(d0) -> ()>

func.func @vector_contract_to_scalar_f16(%a: vector<8xf16>, %b: vector<8xf16>, %acc: f16) -> f16 {
  %r = vector.contract {indexing_maps = [#map, #map, #acc], iterator_types = ["reduction"], kind = #vector.kind<add>} %a, %b, %acc : vector<8xf16>, vector<8xf16> into f16
  return %r : f16
}

// SCALAR-LABEL: func @vector_contract_to_scalar_f16(
// SCALAR-SAME:    %[[A:.*]]: vector<8xf16>, %[[B:.*]]: vector<8xf16>, %[[ACC:.*]]: f16) -> f16 {
// SCALAR:         %[[A0:.*]] = vector.extract_strided_slice %[[A]] offsets = [0], sizes = [4], strides = [1] : vector<8xf16> to vector<4xf16>
// SCALAR:         %[[B0:.*]] = vector.extract_strided_slice %[[B]] offsets = [0], sizes = [4], strides = [1] : vector<8xf16> to vector<4xf16>
// SCALAR:         %[[R0:.*]] = vector.contract {{.*}} %[[A0]], %[[B0]], %[[ACC]] : vector<4xf16>, vector<4xf16> into f16
// SCALAR:         %[[A1:.*]] = vector.extract_strided_slice %[[A]] offsets = [4], sizes = [4], strides = [1] : vector<8xf16> to vector<4xf16>
// SCALAR:         %[[B1:.*]] = vector.extract_strided_slice %[[B]] offsets = [4], sizes = [4], strides = [1] : vector<8xf16> to vector<4xf16>
// SCALAR:         %[[R1:.*]] = vector.contract {{.*}} %[[A1]], %[[B1]], %[[R0]] : vector<4xf16>, vector<4xf16> into f16
// SCALAR:         return %[[R1]] : f16
