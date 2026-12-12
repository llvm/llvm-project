// RUN: mlir-opt %s -transform-interpreter -split-input-file | FileCheck %s

///----------------------------------------------------------------------------------------
/// Tests for tensor.insert_slice
///----------------------------------------------------------------------------------------

func.func private @insert_slice_static_sizes(%source: tensor<?x3x?x1xi32>) -> tensor<5x3xi32> {
  %c2 = arith.constant 2 : index
  %init = tensor.empty() : tensor<5x3xi32>

  %source_slice = tensor.extract_slice %source[0, %c2, 0, 0] [1, 1, 5, 1] [1, 1, 1, 1] : tensor<?x3x?x1xi32> to tensor<5x1xi32>
  %res = tensor.insert_slice %source_slice into %init[0, %c2] [5, 1] [1, 1] : tensor<5x1xi32> into tensor<5x3xi32>

  return %res : tensor<5x3xi32>
}

// CHECK-LABEL:   func.func private @insert_slice_static_sizes(
// CHECK-SAME:      %[[SEC:.*]]: tensor<?x3x?x1xi32>) -> tensor<5x3xi32> {
// CHECK:           %[[C_2:.*]] = arith.constant 2 : index
// CHECK:           %[[INIT:.*]] = tensor.empty() : tensor<5x3xi32>
// CHECK:           %[[SRC_SLICE:.*]] = tensor.extract_slice %[[SEC]][0, %[[C_2]], 0, 0] [1, 1, 5, 1] [1, 1, 1, 1] : tensor<?x3x?x1xi32> to tensor<5x1xi32>
// CHECK-DAG:       %[[PAD:.*]] = arith.constant 0 : i32
// CHECK-DAG:       %[[C_0_1:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C_0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C_5:.*]] = arith.constant 5 : index
// CHECK-DAG:       %[[C_1:.*]] = arith.constant 1 : index
// CHECK:           %[[MASK_READ:.*]] = vector.create_mask %[[C_5]], %[[C_1]] : vector<8x1xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK_READ]] { vector.transfer_read %[[SRC_SLICE]][%[[C_0]], %[[C_0]]], %[[PAD]] {{.*}} : tensor<5x1xi32>, vector<8x1xi32> } : vector<8x1xi1> -> vector<8x1xi32>
// CHECK-DAG:       %[[C_0_2:.*]] = arith.constant 0 : index
// CHECK:           %[[C_5_1:.*]] = arith.constant 5 : index
// CHECK:           %[[C_1_1:.*]] = arith.constant 1 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[C_5_1]], %[[C_1_1]] : vector<8x1xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[INIT]][%[[C_0_2]], %[[C_2]]]  {in_bounds = [true, true]} : vector<8x1xi32>, tensor<5x3xi32> } : vector<8x1xi1> -> tensor<5x3xi32>
// CHECK:           return %[[RES]] : tensor<5x3xi32>



module attributes {transform.with_named_sequence} {
 transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
   %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
   transform.structured.vectorize %0 vector_sizes [8, 1] : !transform.any_op
   transform.yield
 }
}

// -----

// One of the _source_ dimensions is dynamic (but _destination_ dimensions are static).

func.func private @insert_slice_dynamic_src_dim(%source: tensor<?x3x?x1xi32>, %size: index) -> tensor<5x3xi32> {
  %c2 = arith.constant 2 : index
  %init = tensor.empty() : tensor<5x3xi32>

  %source_slice = tensor.extract_slice %source[0, %c2, 0, 0] [1, 1, %size, 1] [1, 1, 1, 1] : tensor<?x3x?x1xi32> to tensor<?x1xi32>
  %res = tensor.insert_slice %source_slice into %init[0, %c2] [%size, 1] [1, 1] : tensor<?x1xi32> into tensor<5x3xi32>

  return %res : tensor<5x3xi32>
}

// CHECK-LABEL:   func.func private @insert_slice_dynamic_src_dim(
// CHECK-SAME:      %[[SRC:.*]]: tensor<?x3x?x1xi32>,
// CHECK-SAME:      %[[SIZE:.*]]: index) -> tensor<5x3xi32> {
// CHECK:           %[[C_2:.*]] = arith.constant 2 : index
// CHECK:           %[[INIT:.*]] = tensor.empty() : tensor<5x3xi32>
// CHECK:           %[[SRC_SLICE:.*]] = tensor.extract_slice %[[SRC]][0, %[[C_2]], 0, 0] [1, 1, %[[SIZE]], 1] [1, 1, 1, 1] : tensor<?x3x?x1xi32> to tensor<?x1xi32>
// CHECK-DAG:       %[[PAD:.*]] = arith.constant 0 : i32
// CHECK-DAG:       %[[C_1:.*]] = arith.constant 1 : index
// CHECK-DAG:       %[[C_0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C_0_1:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C_0_2:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[D0:.*]] = tensor.dim %[[SRC_SLICE]], %[[C_0_2]] : tensor<?x1xi32>
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[D0]], %[[C_1]] : vector<8x1xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[SRC_SLICE]][%[[C_0_1]], %[[C_0_1]]], %[[PAD]] {{.*}} : tensor<?x1xi32>, vector<8x1xi32> } : vector<8x1xi1> -> vector<8x1xi32>
// CHECK:           %[[C_0_2:.*]] = arith.constant 0 : index
// CHECK:           %[[C_1_1:.*]] = arith.constant 1 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[SIZE]], %[[C_1_1]] : vector<8x1xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[INIT]][%[[C_0_2]], %[[C_2]]]  {in_bounds = [true, true]} : vector<8x1xi32>, tensor<5x3xi32> } : vector<8x1xi1> -> tensor<5x3xi32>
// CHECK:           return %[[RES]] : tensor<5x3xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [8, 1] : !transform.any_op
    transform.yield
  }
 }

// -----

func.func private @insert_slice_dynamic_src_dim_non_leading_unit_dim_dropped(
    %source: tensor<?x4xi32>, %size: index) -> tensor<8x1x4xi32> {
  %pad = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<8x1x4xi32>
  %init = linalg.fill ins(%pad : i32) outs(%empty : tensor<8x1x4xi32>) -> tensor<8x1x4xi32>
  %res = tensor.insert_slice %source into %init[0, 0, 0] [%size, 1, 4] [1, 1, 1] : tensor<?x4xi32> into tensor<8x1x4xi32>
  return %res : tensor<8x1x4xi32>
}

// CHECK-DAG: #[[$MAP_0_2:.*]] = affine_map<(d0, d1, d2) -> (d0, d2)>

// CHECK-LABEL:   func.func private @insert_slice_dynamic_src_dim_non_leading_unit_dim_dropped(
// CHECK-SAME:      %[[SRC:.*]]: tensor<?x4xi32>,
// CHECK-SAME:      %[[SIZE:.*]]: index) -> tensor<8x1x4xi32> {
// CHECK-DAG:       %[[PAD:.*]] = arith.constant 0 : i32

/// 1. Empty + fill
// CHECK:           %[[INIT:.*]] = linalg.fill ins(%[[PAD]] : i32) outs({{.*}} : tensor<8x1x4xi32>) -> tensor<8x1x4xi32>

/// 2. Read
// CHECK-DAG:       %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_1:.*]] = arith.constant 0 : index
// CHECK:           %[[DIM:.*]] = tensor.dim %[[SRC]], %[[C0_1]] : tensor<?x4xi32>
// CHECK:           %[[C4:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[DIM]], %[[C4]] : vector<8x4xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[SRC]][%{{.*}}, %{{.*}}], %[[PAD]] {{.*}} : tensor<?x4xi32>, vector<8x4xi32>

/// 3. Write
// Dim 1 is dropped, so the source dims map to result dims 0 and 2.
// CHECK:           %[[C4_1:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[SIZE]], %[[C4_1]] : vector<8x4xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[INIT]][%{{.*}}, %{{.*}}, %{{.*}}] {{.*}}permutation_map = #[[$MAP_0_2]]{{.*}} : vector<8x4xi32>, tensor<8x1x4xi32> } : vector<8x4xi1> -> tensor<8x1x4xi32>
// CHECK:           return %[[RES]] : tensor<8x1x4xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 : !transform.any_op
    transform.yield
  }
 }

// -----

func.func private @insert_slice_dynamic_src_dim_leading_unit_dim_dropped(
    %source: tensor<?x4xi32>, %size: index) -> tensor<1x8x4xi32> {
  %pad = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<1x8x4xi32>
  %init = linalg.fill ins(%pad : i32) outs(%empty : tensor<1x8x4xi32>) -> tensor<1x8x4xi32>
  %res = tensor.insert_slice %source into %init[0, 0, 0] [1, %size, 4] [1, 1, 1] : tensor<?x4xi32> into tensor<1x8x4xi32>
  return %res : tensor<1x8x4xi32>
}

// CHECK-LABEL:   func.func private @insert_slice_dynamic_src_dim_leading_unit_dim_dropped(
// CHECK-SAME:      %[[SRC:.*]]: tensor<?x4xi32>,
// CHECK-SAME:      %[[SIZE:.*]]: index) -> tensor<1x8x4xi32> {
// CHECK-DAG:       %[[PAD:.*]] = arith.constant 0 : i32

/// 1. Empty + fill
// CHECK:           %[[INIT:.*]] = linalg.fill ins(%[[PAD]] : i32) outs({{.*}} : tensor<1x8x4xi32>) -> tensor<1x8x4xi32>

/// 2. Read
// CHECK-DAG:       %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_1:.*]] = arith.constant 0 : index
// CHECK:           %[[DIM:.*]] = tensor.dim %[[SRC]], %[[C0_1]] : tensor<?x4xi32>
// CHECK:           %[[C4:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[DIM]], %[[C4]] : vector<8x4xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[SRC]][%{{.*}}, %{{.*}}], %[[PAD]] {{.*}} : tensor<?x4xi32>, vector<8x4xi32>

/// 3. Write
// Dim 0 is dropped, so the source dims are already the trailing result dims.
// CHECK-NOT:       permutation_map
// CHECK:           %[[C4_1:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[SIZE]], %[[C4_1]] : vector<8x4xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[INIT]][%{{.*}}, %{{.*}}, %{{.*}}] {{.*}} : vector<8x4xi32>, tensor<1x8x4xi32> } : vector<8x4xi1> -> tensor<1x8x4xi32>
// CHECK:           return %[[RES]] : tensor<1x8x4xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 : !transform.any_op
    transform.yield
  }
 }

// -----

func.func private @insert_slice_dynamic_src_dim_trailing_unit_dim_dropped(
    %source: tensor<?x4xi32>, %size: index) -> tensor<8x4x1xi32> {
  %pad = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<8x4x1xi32>
  %init = linalg.fill ins(%pad : i32) outs(%empty : tensor<8x4x1xi32>) -> tensor<8x4x1xi32>
  %res = tensor.insert_slice %source into %init[0, 0, 0] [%size, 4, 1] [1, 1, 1] : tensor<?x4xi32> into tensor<8x4x1xi32>
  return %res : tensor<8x4x1xi32>
}

// CHECK-DAG: #[[$MAP_0_1:.*]] = affine_map<(d0, d1, d2) -> (d0, d1)>

// CHECK-LABEL:   func.func private @insert_slice_dynamic_src_dim_trailing_unit_dim_dropped(
// CHECK-SAME:      %[[SRC:.*]]: tensor<?x4xi32>,
// CHECK-SAME:      %[[SIZE:.*]]: index) -> tensor<8x4x1xi32> {
// CHECK-DAG:       %[[PAD:.*]] = arith.constant 0 : i32

/// 1. Empty + fill
// CHECK:           %[[INIT:.*]] = linalg.fill ins(%[[PAD]] : i32) outs({{.*}} : tensor<8x4x1xi32>) -> tensor<8x4x1xi32>

/// 2. Read
// CHECK-DAG:       %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_1:.*]] = arith.constant 0 : index
// CHECK:           %[[DIM:.*]] = tensor.dim %[[SRC]], %[[C0_1]] : tensor<?x4xi32>
// CHECK:           %[[C4:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[DIM]], %[[C4]] : vector<8x4xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[SRC]][%{{.*}}, %{{.*}}], %[[PAD]] {{.*}} : tensor<?x4xi32>, vector<8x4xi32>

/// 3. Write
// Dim 2 is dropped, so the source dims map to result dims 0 and 1.
// CHECK:           %[[C4_1:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[SIZE]], %[[C4_1]] : vector<8x4xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[INIT]][%{{.*}}, %{{.*}}, %{{.*}}] {{.*}}permutation_map = #[[$MAP_0_1]]{{.*}} : vector<8x4xi32>, tensor<8x4x1xi32> } : vector<8x4xi1> -> tensor<8x4x1xi32>
// CHECK:           return %[[RES]] : tensor<8x4x1xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 : !transform.any_op
    transform.yield
  }
 }

// -----

func.func private @insert_slice_dynamic_src_dim_leading_and_trailing_unit_dims_dropped(
    %source: tensor<?x4xi32>, %size: index) -> tensor<1x8x4x1xi32> {
  %pad = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<1x8x4x1xi32>
  %init = linalg.fill ins(%pad : i32) outs(%empty : tensor<1x8x4x1xi32>) -> tensor<1x8x4x1xi32>
  %res = tensor.insert_slice %source into %init[0, 0, 0, 0] [1, %size, 4, 1] [1, 1, 1, 1] : tensor<?x4xi32> into tensor<1x8x4x1xi32>
  return %res : tensor<1x8x4x1xi32>
}

// CHECK-DAG: #[[$MAP_1_2:.*]] = affine_map<(d0, d1, d2, d3) -> (d1, d2)>

// CHECK-LABEL:   func.func private @insert_slice_dynamic_src_dim_leading_and_trailing_unit_dims_dropped(
// CHECK-SAME:      %[[SRC:.*]]: tensor<?x4xi32>,
// CHECK-SAME:      %[[SIZE:.*]]: index) -> tensor<1x8x4x1xi32> {
// CHECK-DAG:       %[[PAD:.*]] = arith.constant 0 : i32

/// 1. Empty + fill
// CHECK:           %[[INIT:.*]] = linalg.fill ins(%[[PAD]] : i32) outs({{.*}} : tensor<1x8x4x1xi32>) -> tensor<1x8x4x1xi32>

/// 2. Read
// CHECK-DAG:       %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_1:.*]] = arith.constant 0 : index
// CHECK:           %[[DIM:.*]] = tensor.dim %[[SRC]], %[[C0_1]] : tensor<?x4xi32>
// CHECK:           %[[C4:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[DIM]], %[[C4]] : vector<8x4xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[SRC]][%{{.*}}, %{{.*}}], %[[PAD]] {{.*}} : tensor<?x4xi32>, vector<8x4xi32>

/// 3. Write
// Dims 0 and 3 are dropped, so the source dims map to result dims 1 and 2.
// CHECK:           %[[C4_1:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[SIZE]], %[[C4_1]] : vector<8x4xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[INIT]][%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}] {{.*}}permutation_map = #[[$MAP_1_2]]{{.*}} : vector<8x4xi32>, tensor<1x8x4x1xi32> } : vector<8x4xi1> -> tensor<1x8x4x1xi32>
// CHECK:           return %[[RES]] : tensor<1x8x4x1xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 : !transform.any_op
    transform.yield
  }
 }

// -----

// One of the _destination_ dimensions is dynamic (but _source_ dimensions are static).

func.func private @insert_slice_dynamic_dest_dim(%source: tensor<?x3x?x1xi32>, %size: index) -> tensor<?x3xi32> {
  %c2 = arith.constant 2 : index
  %init = tensor.empty(%size) : tensor<?x3xi32>

  %source_slice = tensor.extract_slice %source[0, %c2, 0, 0] [1, 1, 5, 1] [1, 1, 1, 1] : tensor<?x3x?x1xi32> to tensor<5x1xi32>
  %res = tensor.insert_slice %source_slice into %init[0, %c2] [5, 1] [1, 1] : tensor<5x1xi32> into tensor<?x3xi32>

  return %res : tensor<?x3xi32>
}

// CHECK-LABEL:   func.func private @insert_slice_dynamic_dest_dim(
// CHECK-SAME:      %[[SRC:.*]]: tensor<?x3x?x1xi32>,
// CHECK-SAME:      %[[SIZE:.*]]: index) -> tensor<?x3xi32> {
// CHECK:           %[[C_2:.*]] = arith.constant 2 : index
// CHECK:           %[[INIT:.*]] = tensor.empty(%[[SIZE]]) : tensor<?x3xi32>
// CHECK:           %[[SRC_SLICE:.*]] = tensor.extract_slice %[[SRC]][0, %[[C_2]], 0, 0] [1, 1, 5, 1] [1, 1, 1, 1] : tensor<?x3x?x1xi32> to tensor<5x1xi32>
// CHECK-DAG:       %[[PAD:.*]] = arith.constant 0 : i32
// CHECK-DAG:       %[[C_5:.*]] = arith.constant 5 : index
// CHECK-DAG:       %[[C_1:.*]] = arith.constant 1 : index
// CHECK-DAG:       %[[MASK:.*]] = vector.create_mask %[[C_5]], %[[C_1]] : vector<8x1xi1>
// CHECK-DAG:       %[[C_0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C_0_1:.*]] = arith.constant 0 : index
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[SRC_SLICE]][%[[C_0_1]], %[[C_0_1]]], %[[PAD]] {{.*}} : tensor<5x1xi32>, vector<8x1xi32> } : vector<8x1xi1> -> vector<8x1xi32>

// CHECK:           %[[C_0_2:.*]] = arith.constant 0 : index
// CHECK:           %[[C_5_1:.*]] = arith.constant 5 : index
// CHECK:           %[[C_1_1:.*]] = arith.constant 1 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[C_5_1]], %[[C_1_1]] : vector<8x1xi1>

// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[INIT]][%[[C_0_2]], %[[C_2]]]  {in_bounds = [true, true]} : vector<8x1xi32>, tensor<?x3xi32> } : vector<8x1xi1> -> tensor<?x3xi32>
// CHECK:           return %[[RES]] : tensor<?x3xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [8, 1] : !transform.any_op
    transform.yield
  }
 }

// -----

// At least one _source_ and one _destination_ dimensions are dynamic.

func.func private @insert_slice_dynamic_source_and_dest_dim(%source: tensor<?x3x?x1xi32>, %size: index) -> tensor<?x3xi32> {
  %c2 = arith.constant 2 : index
  %init = tensor.empty(%size) : tensor<?x3xi32>

  %source_slice = tensor.extract_slice %source[0, %c2, 0, 0] [1, 1, %size, 1] [1, 1, 1, 1] : tensor<?x3x?x1xi32> to tensor<?x1xi32>
  %res = tensor.insert_slice %source_slice into %init[0, %c2] [%size, 1] [1, 1] : tensor<?x1xi32> into tensor<?x3xi32>

  return %res : tensor<?x3xi32>
}

// CHECK-LABEL:   func.func private @insert_slice_dynamic_source_and_dest_dim(
// CHECK-SAME:      %[[SRC:.*]]: tensor<?x3x?x1xi32>,
// CHECK-SAME:      %[[SIZE:.*]]: index) -> tensor<?x3xi32> {
// CHECK:           %[[C_2:.*]] = arith.constant 2 : index
// CHECK:           %[[INIT:.*]] = tensor.empty(%[[SIZE]]) : tensor<?x3xi32>
// CHECK:           %[[SRC_SLICE:.*]] = tensor.extract_slice %[[SRC]][0, %[[C_2]], 0, 0] [1, 1, %[[SIZE]], 1] [1, 1, 1, 1] : tensor<?x3x?x1xi32> to tensor<?x1xi32>
// CHECK-DAG:       %[[PAD:.*]] = arith.constant 0 : i32
// CHECK-DAG:       %[[C0_0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_1:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C0_2:.*]] = arith.constant 0 : index
// CHECK:           %[[D0:.*]] = tensor.dim %[[SRC_SLICE]], %[[C0_2]] : tensor<?x1xi32>
// CHECK:           %[[C1:.*]] = arith.constant 1 : index
// CHECK:           %[[MASK:.*]] = vector.create_mask %[[D0]], %[[C1]] : vector<8x1xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK]] { vector.transfer_read %[[SRC_SLICE]][%[[C0_1]], %[[C0_1]]], %[[PAD]] {{.*}} : tensor<?x1xi32>, vector<8x1xi32> } : vector<8x1xi1> -> vector<8x1xi32>

// CHECK:           %[[C_0_3:.*]] = arith.constant 0 : index
// CHECK:           %[[C_1_1:.*]] = arith.constant 1 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[SIZE]], %[[C_1_1]] : vector<8x1xi1>

// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[INIT]][%[[C_0_3]], %[[C_2]]]  {in_bounds = [true, true]} : vector<8x1xi32>, tensor<?x3xi32> } : vector<8x1xi1> -> tensor<?x3xi32>


 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [8, 1] : !transform.any_op
    transform.yield
  }
 }

// -----

// The destination is static and the insert index is a non-zero constant. The
// vector fits in the destination, but not from offset 6: only 2 elements are
// left, so the write needs a mask.

func.func private @insert_slice_constant_non_zero_offset(
    %source: tensor<?xi32>, %dest: tensor<8xi32>, %size: index) -> tensor<8xi32> {
  %res = tensor.insert_slice %source into %dest[6] [%size] [1] : tensor<?xi32> into tensor<8xi32>
  return %res : tensor<8xi32>
}
// CHECK-LABEL:   func.func private @insert_slice_constant_non_zero_offset(
// CHECK-SAME:      %{{.*}}: tensor<?xi32>, %{{.*}}: tensor<8xi32>, %[[SIZE:.*]]: index)
// CHECK:           %[[READ:.*]] = vector.mask %{{.*}} { vector.transfer_read
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[SIZE]] : vector<4xi1>
// CHECK:           vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]]

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [4] : !transform.any_op
    transform.yield
  }
 }

// -----

// The vector shape equals the destination shape, but the insert index for dim 1
// is 2: only 6 elements are left in that dim, so the write needs a mask.

func.func private @insert_slice_vector_matches_dest_non_zero_offset(
    %source: tensor<4x6xi32>, %dest: tensor<4x8xi32>) -> tensor<4x8xi32> {
  %res = tensor.insert_slice %source into %dest[0, 2] [4, 6] [1, 1] : tensor<4x6xi32> into tensor<4x8xi32>
  return %res : tensor<4x8xi32>
}

// CHECK-LABEL:   func.func private @insert_slice_vector_matches_dest_non_zero_offset(
// CHECK-SAME:      %[[SRC:.*]]: tensor<4x6xi32>,
// CHECK-SAME:      %[[DEST:.*]]: tensor<4x8xi32>) -> tensor<4x8xi32> {
// CHECK:           %[[PAD:.*]] = arith.constant 0 : i32
// CHECK:           %[[C_0:.*]] = arith.constant 0 : index
// CHECK:           %[[C_0_1:.*]] = arith.constant 0 : index
// CHECK:           %[[C_4:.*]] = arith.constant 4 : index
// CHECK:           %[[C_6:.*]] = arith.constant 6 : index
// CHECK:           %[[MASK_READ:.*]] = vector.create_mask %[[C_4]], %[[C_6]] : vector<4x8xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK_READ]] { vector.transfer_read %[[SRC]][%[[C_0_1]], %[[C_0_1]]], %[[PAD]] {in_bounds = [true, true]} : tensor<4x6xi32>, vector<4x8xi32> } : vector<4x8xi1> -> vector<4x8xi32>
// CHECK:           %[[C_0_2:.*]] = arith.constant 0 : index
// CHECK:           %[[C_2:.*]] = arith.constant 2 : index
// CHECK:           %[[C_4_1:.*]] = arith.constant 4 : index
// CHECK:           %[[C_6_1:.*]] = arith.constant 6 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[C_4_1]], %[[C_6_1]] : vector<4x8xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[DEST]][%[[C_0_2]], %[[C_2]]] {in_bounds = [true, true]} : vector<4x8xi32>, tensor<4x8xi32> } : vector<4x8xi1> -> tensor<4x8xi32>
// CHECK:           return %[[RES]] : tensor<4x8xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [4, 8] : !transform.any_op
    transform.yield
  }
 }

// -----

// One of the destination dimensions is dynamic and the the corresponding
// insert index is != 0. Make sure that the mask is computed correctly.

func.func private @insert_slice_non_zero_offset_for_dyn_dim(%source: tensor<?x3x?x1xi32>, %size: index) -> tensor<?x3xi32> {
  %c2 = arith.constant 2 : index
  %init = tensor.empty(%size) : tensor<?x3xi32>

  %source_slice = tensor.extract_slice %source[0, %c2, 0, 0] [1, 1, 6, 1] [1, 1, 1, 1] : tensor<?x3x?x1xi32> to tensor<6x1xi32>
  %res = tensor.insert_slice %source_slice into %init[%c2, 0] [6, 1] [1, 1] : tensor<6x1xi32> into tensor<?x3xi32>

  return %res : tensor<?x3xi32>
}

// CHECK-LABEL:   func.func private @insert_slice_non_zero_offset_for_dyn_dim(
// CHECK-SAME:      %[[SRC:.*]]: tensor<?x3x?x1xi32>,
// CHECK-SAME:      %[[SIZE:.*]]: index) -> tensor<?x3xi32> {
// CHECK:           %[[CST_2:.*]] = arith.constant 2 : index

// CHECK:           %[[INIT:.*]] = tensor.empty(%[[SIZE]]) : tensor<?x3xi32>
// CHECK:           %[[SRC_SLICE:.*]] = tensor.extract_slice %[[SRC]][0, %[[CST_2]], 0, 0]

/// Read Op
// CHECK:           %[[READ:.*]] = {{.*}} vector.transfer_read %[[SRC_SLICE]]

/// Mask for the write operatoin
// CHECK:           %[[CST_0:.*]] = arith.constant 0 : index
// CHECK:           %[[CST_6:.*]] = arith.constant 6 : index
// CHECK:           %[[CST_1:.*]] = arith.constant 1 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[CST_6]], %[[CST_1]] : vector<8x1xi1>

/// Write Op
// CHECK:           vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[INIT]]

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [8, 1] : !transform.any_op
    transform.yield
  }
 }

// -----

/// Dim 1 is dropped, so the vector is written to result dims 0 and 2. Its shape
/// (1x4) equals the trailing result dims (1x4), but result dim 0 is dynamic, so
/// the write needs a mask. The mask sizes come from result dims 0 and 2.

func.func private @insert_slice_non_leading_unit_dim_dropped_dynamic_dest_dim(
    %source: tensor<?x4xi32>, %dest: tensor<?x1x4xi32>, %size: index, %offset: index) -> tensor<?x1x4xi32> {
  %res = tensor.insert_slice %source into %dest[%offset, 0, 0] [%size, 1, 4] [1, 1, 1] : tensor<?x4xi32> into tensor<?x1x4xi32>
  return %res : tensor<?x1x4xi32>
}

// CHECK-DAG: #[[$MAP_D0_D2:.*]] = affine_map<(d0, d1, d2) -> (d0, d2)>

// CHECK-LABEL:   func.func private @insert_slice_non_leading_unit_dim_dropped_dynamic_dest_dim(
// CHECK-SAME:      %[[SRC:.*]]: tensor<?x4xi32>,
// CHECK-SAME:      %[[DEST:.*]]: tensor<?x1x4xi32>,
// CHECK-SAME:      %[[SIZE:.*]]: index,
// CHECK-SAME:      %[[OFFSET:.*]]: index) -> tensor<?x1x4xi32> {
// CHECK:           %[[PAD:.*]] = arith.constant 0 : i32
// CHECK:           %[[C_0:.*]] = arith.constant 0 : index
// CHECK:           %[[C_0_1:.*]] = arith.constant 0 : index
// CHECK:           %[[C_0_2:.*]] = arith.constant 0 : index
// CHECK:           %[[SRC_DIM_0:.*]] = tensor.dim %[[SRC]], %[[C_0_2]] : tensor<?x4xi32>
// CHECK:           %[[C_4:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK_READ:.*]] = vector.create_mask %[[SRC_DIM_0]], %[[C_4]] : vector<1x4xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK_READ]] { vector.transfer_read %[[SRC]][%[[C_0_1]], %[[C_0_1]]], %[[PAD]] {in_bounds = [true, true]} : tensor<?x4xi32>, vector<1x4xi32> } : vector<1x4xi1> -> vector<1x4xi32>
// CHECK:           %[[C_0_3:.*]] = arith.constant 0 : index
// CHECK:           %[[C_0_4:.*]] = arith.constant 0 : index
// CHECK:           %[[C_4_1:.*]] = arith.constant 4 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[SIZE]], %[[C_4_1]] : vector<1x4xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[DEST]][%[[OFFSET]], %[[C_0_3]], %[[C_0_4]]] {in_bounds = [true, true], permutation_map = #[[$MAP_D0_D2]]} : vector<1x4xi32>, tensor<?x1x4xi32> } : vector<1x4xi1> -> tensor<?x1x4xi32>
// CHECK:           return %[[RES]] : tensor<?x1x4xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [1, 4] : !transform.any_op
    transform.yield
  }
 }

// -----

/// The leading unit dim is dropped and the insert index for result dim 1 is
/// != 0. The source has fewer dims than the result, so each mask size must be
/// the slice size of the result dim it is written to (2, 2).

func.func private @insert_slice_leading_unit_dim_dropped_non_zero_offset(
    %source: tensor<2x2xi32>, %dest: tensor<1x8x8xi32>) -> tensor<1x8x8xi32> {
  %res = tensor.insert_slice %source into %dest[0, 6, 0] [1, 2, 2] [1, 1, 1] : tensor<2x2xi32> into tensor<1x8x8xi32>
  return %res : tensor<1x8x8xi32>
}

// CHECK-LABEL:   func.func private @insert_slice_leading_unit_dim_dropped_non_zero_offset(
// CHECK-SAME:      %[[SRC:.*]]: tensor<2x2xi32>,
// CHECK-SAME:      %[[DEST:.*]]: tensor<1x8x8xi32>) -> tensor<1x8x8xi32> {
// CHECK:           %[[PAD:.*]] = arith.constant 0 : i32
// CHECK:           %[[C_0:.*]] = arith.constant 0 : index
// CHECK:           %[[C_0_1:.*]] = arith.constant 0 : index
// CHECK:           %[[C_2:.*]] = arith.constant 2 : index
// CHECK:           %[[C_2_1:.*]] = arith.constant 2 : index
// CHECK:           %[[MASK_READ:.*]] = vector.create_mask %[[C_2]], %[[C_2_1]] : vector<4x2xi1>
// CHECK:           %[[READ:.*]] = vector.mask %[[MASK_READ]] { vector.transfer_read %[[SRC]][%[[C_0_1]], %[[C_0_1]]], %[[PAD]] {in_bounds = [true, true]} : tensor<2x2xi32>, vector<4x2xi32> } : vector<4x2xi1> -> vector<4x2xi32>
// CHECK:           %[[C_0_2:.*]] = arith.constant 0 : index
// CHECK:           %[[C_6:.*]] = arith.constant 6 : index
// CHECK:           %[[C_0_3:.*]] = arith.constant 0 : index
// CHECK:           %[[C_2_2:.*]] = arith.constant 2 : index
// CHECK:           %[[C_2_3:.*]] = arith.constant 2 : index
// CHECK:           %[[MASK_WRITE:.*]] = vector.create_mask %[[C_2_2]], %[[C_2_3]] : vector<4x2xi1>
// CHECK:           %[[RES:.*]] = vector.mask %[[MASK_WRITE]] { vector.transfer_write %[[READ]], %[[DEST]][%[[C_0_2]], %[[C_6]], %[[C_0_3]]] {in_bounds = [true, true]} : vector<4x2xi32>, tensor<1x8x8xi32> } : vector<4x2xi1> -> tensor<1x8x8xi32>
// CHECK:           return %[[RES]] : tensor<1x8x8xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [4, 2] : !transform.any_op
    transform.yield
  }
 }

// -----

/// The slice's unit dim 1 is dropped (sizes [4, 1, 4], source 4x4), so the
/// vector is written to result dims 0 and 2. It fits in both from their
/// indices (4 <= 8 - 2, 4 <= 8 - 0), so the write needs no mask. Result dim 1
/// has size 8, so its index can be non-zero (6); that index must not affect
/// the mask.

func.func private @insert_slice_non_leading_unit_dim_dropped_non_zero_offsets(
    %source: tensor<4x4xi32>, %dest: tensor<8x8x8xi32>) -> tensor<8x8x8xi32> {
  %res = tensor.insert_slice %source into %dest[2, 6, 0] [4, 1, 4] [1, 1, 1] : tensor<4x4xi32> into tensor<8x8x8xi32>
  return %res : tensor<8x8x8xi32>
}

// CHECK-DAG: #[[$MAP_D0_D2:.*]] = affine_map<(d0, d1, d2) -> (d0, d2)>

// CHECK-LABEL:   func.func private @insert_slice_non_leading_unit_dim_dropped_non_zero_offsets(
// CHECK-SAME:      %[[SRC:.*]]: tensor<4x4xi32>,
// CHECK-SAME:      %[[DEST:.*]]: tensor<8x8x8xi32>) -> tensor<8x8x8xi32> {
// CHECK:           %[[PAD:.*]] = arith.constant 0 : i32
// CHECK:           %[[C_0:.*]] = arith.constant 0 : index
// CHECK:           %[[C_0_1:.*]] = arith.constant 0 : index
// CHECK:           %[[READ:.*]] = vector.transfer_read %[[SRC]][%[[C_0_1]], %[[C_0_1]]], %[[PAD]] {in_bounds = [true, true]} : tensor<4x4xi32>, vector<4x4xi32>
// CHECK-NEXT:      %[[C_2:.*]] = arith.constant 2 : index
// CHECK:           %[[C_6:.*]] = arith.constant 6 : index
// CHECK:           %[[C_0_2:.*]] = arith.constant 0 : index
// CHECK:           %[[RES:.*]] = vector.transfer_write %[[READ]], %[[DEST]][%[[C_2]], %[[C_6]], %[[C_0_2]]] {in_bounds = [true, true], permutation_map = #[[$MAP_D0_D2]]} : vector<4x4xi32>, tensor<8x8x8xi32>
// CHECK-NEXT:      return %[[RES]] : tensor<8x8x8xi32>

 module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["tensor.insert_slice"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %0 vector_sizes [4, 4] : !transform.any_op
    transform.yield
  }
 }
